//! WASAPI playback for the phone's LPCM audio (48 kHz, 16-bit, stereo).
//!
//! The RTP worker hands PCM chunks to a bounded channel; a dedicated thread
//! owns the COM/WASAPI objects and renders to the default output device.
//! Audio is best-effort: a full queue drops chunks and a device failure is
//! logged, but neither blocks nor ends the video session.

use crate::runtime::AppState;
use anyhow::{Context, Result};
use std::{
    collections::VecDeque,
    sync::{
        atomic::{AtomicU64, Ordering},
        mpsc::{self, RecvTimeoutError, SyncSender, TrySendError},
        Arc,
    },
    thread,
    time::Duration,
};
use windows::Win32::{
    Media::Audio::{
        eConsole, eRender, IAudioClient, IAudioRenderClient, IMMDeviceEnumerator,
        MMDeviceEnumerator, AUDCLNT_SHAREMODE_SHARED, AUDCLNT_STREAMFLAGS_AUTOCONVERTPCM,
        AUDCLNT_STREAMFLAGS_SRC_DEFAULT_QUALITY, WAVEFORMATEX, WAVE_FORMAT_PCM,
    },
    System::Com::{
        CoCreateInstance, CoInitializeEx, CoUninitialize, CLSCTX_ALL, COINIT_MULTITHREADED,
    },
};

const SAMPLE_RATE: u32 = 48_000;
const CHANNELS: u16 = 2;
const BITS: u16 = 16;
const BLOCK_ALIGN: u16 = CHANNELS * BITS / 8;
/// ~10 ms of PCM per PES is typical; 48 queued chunks bound the added
/// latency to roughly half a second in the worst case, and the render
/// thread trims its own queue much tighter than that.
const QUEUE_CHUNKS: usize = 48;
/// Render-thread backlog cap: 250 ms of PCM. Older audio is dropped so
/// playback stays near the picture instead of drifting behind it.
const MAX_BACKLOG_BYTES: usize = (SAMPLE_RATE as usize) * (BLOCK_ALIGN as usize) / 4;

pub struct AudioPlayer {
    sender: Option<SyncSender<Vec<u8>>>,
    worker: Option<thread::JoinHandle<()>>,
    dropped: Arc<AtomicU64>,
}

impl AudioPlayer {
    pub fn start(state: Arc<AppState>) -> Self {
        let (sender, receiver) = mpsc::sync_channel::<Vec<u8>>(QUEUE_CHUNKS);
        let dropped = Arc::new(AtomicU64::new(0));
        let worker = thread::spawn(move || {
            if let Err(error) = render(&state, receiver) {
                state.log(format!(
                    "Audio playback unavailable, continuing with video only: {error:#}"
                ));
            }
        });
        Self {
            sender: Some(sender),
            worker: Some(worker),
            dropped,
        }
    }

    /// Queue one PCM chunk without ever blocking the caller.
    pub fn push(&self, pcm: Vec<u8>) {
        let Some(sender) = &self.sender else { return };
        match sender.try_send(pcm) {
            Ok(()) => {}
            Err(TrySendError::Full(_)) | Err(TrySendError::Disconnected(_)) => {
                self.dropped.fetch_add(1, Ordering::Relaxed);
            }
        }
    }

    pub fn dropped_chunks(&self) -> u64 {
        self.dropped.load(Ordering::Relaxed)
    }

    pub fn stop(mut self) {
        self.sender.take();
        if let Some(worker) = self.worker.take() {
            let _ = worker.join();
        }
    }
}

fn render(state: &AppState, receiver: mpsc::Receiver<Vec<u8>>) -> Result<()> {
    unsafe {
        CoInitializeEx(None, COINIT_MULTITHREADED)
            .ok()
            .context("COM initialization for audio failed")?;
    }
    let result = render_inner(state, receiver);
    unsafe {
        CoUninitialize();
    }
    result
}

fn render_inner(state: &AppState, receiver: mpsc::Receiver<Vec<u8>>) -> Result<()> {
    let format = WAVEFORMATEX {
        wFormatTag: WAVE_FORMAT_PCM as u16,
        nChannels: CHANNELS,
        nSamplesPerSec: SAMPLE_RATE,
        nAvgBytesPerSec: SAMPLE_RATE * u32::from(BLOCK_ALIGN),
        nBlockAlign: BLOCK_ALIGN,
        wBitsPerSample: BITS,
        cbSize: 0,
    };
    let (client, render_client, buffer_frames) = unsafe {
        let enumerator: IMMDeviceEnumerator =
            CoCreateInstance(&MMDeviceEnumerator, None, CLSCTX_ALL)
                .context("Could not create the audio device enumerator")?;
        let device = enumerator
            .GetDefaultAudioEndpoint(eRender, eConsole)
            .context("No default audio output device")?;
        let client: IAudioClient = device
            .Activate(CLSCTX_ALL, None)
            .context("Could not activate the audio client")?;
        // 100 ms shared-mode buffer; AUTOCONVERTPCM lets Windows resample
        // to whatever the output device actually runs at.
        client
            .Initialize(
                AUDCLNT_SHAREMODE_SHARED,
                AUDCLNT_STREAMFLAGS_AUTOCONVERTPCM | AUDCLNT_STREAMFLAGS_SRC_DEFAULT_QUALITY,
                1_000_000,
                0,
                &format,
                None,
            )
            .context("Could not initialize the audio stream")?;
        let buffer_frames = client.GetBufferSize()?;
        let render_client: IAudioRenderClient = client.GetService()?;
        (client, render_client, buffer_frames)
    };

    let mut backlog: VecDeque<u8> = VecDeque::new();
    let mut started = false;
    let mut logged_start = false;
    loop {
        match receiver.recv_timeout(Duration::from_millis(5)) {
            Ok(chunk) => {
                backlog.extend(chunk);
                // Keep playback near the picture: drop the oldest audio
                // beyond the backlog cap, aligned to a stereo frame.
                if backlog.len() > MAX_BACKLOG_BYTES {
                    let excess = (backlog.len() - MAX_BACKLOG_BYTES) / usize::from(BLOCK_ALIGN)
                        * usize::from(BLOCK_ALIGN);
                    backlog.drain(..excess);
                }
                while let Ok(chunk) = receiver.try_recv() {
                    backlog.extend(chunk);
                }
            }
            Err(RecvTimeoutError::Timeout) => {}
            Err(RecvTimeoutError::Disconnected) => break,
        }
        if backlog.is_empty() {
            continue;
        }
        unsafe {
            let padding = client.GetCurrentPadding()?;
            let available = buffer_frames.saturating_sub(padding);
            if available == 0 {
                continue;
            }
            let frames = available.min((backlog.len() / usize::from(BLOCK_ALIGN)) as u32);
            if frames == 0 {
                continue;
            }
            let buffer = render_client.GetBuffer(frames)?;
            let bytes = frames as usize * usize::from(BLOCK_ALIGN);
            let target = std::slice::from_raw_parts_mut(buffer, bytes);
            for slot in target.iter_mut() {
                *slot = backlog.pop_front().unwrap_or(0);
            }
            render_client.ReleaseBuffer(frames, 0)?;
            if !started {
                client.Start()?;
                started = true;
                if !logged_start {
                    logged_start = true;
                    state.log("Audio playback started: LPCM 48000 Hz, 16-bit, stereo (WASAPI)");
                }
            }
        }
    }
    if started {
        unsafe {
            let _ = client.Stop();
        }
    }
    Ok(())
}

impl Drop for AudioPlayer {
    fn drop(&mut self) {
        // Closing the channel lets the render thread exit on its own if
        // stop() was skipped on an error path.
        self.sender.take();
    }
}
