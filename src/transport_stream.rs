use anyhow::{bail, Result};

/// Reassembles the H.264 video and LPCM audio PES streams without a media
/// subprocess.
#[derive(Default)]
pub struct TransportStream {
    pmt_pid: Option<u16>,
    video_pid: Option<u16>,
    audio_pid: Option<u16>,
    unsupported_audio: Option<u8>,
    audio_debug: Option<String>,
    audio_debug_done: bool,
    video: PesAssembler,
    audio: PesAssembler,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum FrameKind {
    Video,
    /// 48 kHz, 16-bit, stereo PCM in little-endian byte order, ready for
    /// WASAPI playback.
    Audio,
}

pub struct ElementaryFrame {
    pub kind: FrameKind,
    pub bytes: Vec<u8>,
    pub discontinuity: bool,
}

/// Bounded PES reassembly for one elementary stream. Packet-loss handling
/// mirrors the original video-only implementation: a continuity break drops
/// the partial PES and marks the next complete frame discontinuous.
#[derive(Default)]
struct PesAssembler {
    pes: Vec<u8>,
    expected_size: Option<usize>,
    continuity: Option<u8>,
    assembling: bool,
    discontinuity: bool,
}

impl PesAssembler {
    /// Feed one TS payload. Returns the completed PES elementary bytes
    /// (after the PES header) when a PES finishes.
    fn feed(
        &mut self,
        payload: &[u8],
        start: bool,
        continuity: u8,
        max_size: usize,
        validate: fn(u8) -> bool,
        label: &str,
    ) -> Result<Vec<(Vec<u8>, bool)>> {
        let mut done = Vec::new();
        let broken = self
            .continuity
            .is_some_and(|last| continuity != ((last + 1) & 15));
        self.continuity = Some(continuity);
        if broken {
            self.discard();
        }
        if start {
            if self.assembling {
                if let Some(frame) = self.finish(false, validate, label)? {
                    done.push(frame);
                }
            }
            self.pes.clear();
            self.assembling = true;
            self.expected_size = None;
        }
        if !self.assembling {
            return Ok(done);
        }
        self.pes.extend_from_slice(payload);
        if self.pes.len() > max_size {
            self.discard();
            bail!("{label} PES exceeded its bounded buffer");
        }
        if self.pes.len() >= 6 && self.expected_size.is_none() {
            let length = usize::from(u16::from_be_bytes([self.pes[4], self.pes[5]]));
            if length > 0 {
                self.expected_size = Some(length + 6);
            }
        }
        if self
            .expected_size
            .is_some_and(|size| self.pes.len() >= size)
        {
            if let Some(frame) = self.finish(broken, validate, label)? {
                done.push(frame);
            }
        }
        Ok(done)
    }

    fn finish(
        &mut self,
        discontinuity: bool,
        validate: fn(u8) -> bool,
        label: &str,
    ) -> Result<Option<(Vec<u8>, bool)>> {
        self.assembling = false;
        let size = self.expected_size.take().unwrap_or(self.pes.len());
        if self.pes.len() < 9 || size > self.pes.len() || size < 9 {
            self.pes.clear();
            return Ok(None);
        }
        if self.pes[..3] != [0, 0, 1] || !validate(self.pes[3]) {
            self.pes.clear();
            bail!("Invalid {label} PES header");
        }
        let start = 9 + usize::from(self.pes[8]);
        if start > size {
            self.pes.clear();
            bail!("Invalid PES extension length");
        }
        let bytes = self.pes[start..size].to_vec();
        self.pes.clear();
        if bytes.is_empty() {
            return Ok(None);
        }
        let pending_discontinuity = std::mem::take(&mut self.discontinuity);
        Ok(Some((bytes, discontinuity || pending_discontinuity)))
    }

    fn discard(&mut self) {
        self.pes.clear();
        self.expected_size = None;
        self.assembling = false;
        self.discontinuity = true;
    }
}

fn is_video_stream_id(id: u8) -> bool {
    id & 0xf0 == 0xe0
}

fn is_audio_stream_id(id: u8) -> bool {
    // WFD LPCM travels in private_stream_1 (0xbd); accept the MPEG audio
    // range too so a source that labels it 0xc0 still plays.
    id == 0xbd || (0xc0..=0xdf).contains(&id)
}

/// Convert one WFD LPCM PES payload to little-endian PCM. The payload starts
/// with a 4-byte private-stream header (sub-stream id 0xa0, frame-header
/// count, first-access-unit pointer) followed by big-endian 16-bit samples.
/// Stripping more than those 4 bytes misaligns every sample and turns the
/// audio into static. Payloads without that header are treated as raw
/// big-endian samples.
fn lpcm_to_le(payload: &[u8]) -> Vec<u8> {
    let samples = if payload.len() >= 4 && payload[0] & 0xf0 == 0xa0 {
        &payload[4..]
    } else {
        payload
    };
    let mut out = Vec::with_capacity(samples.len() & !1);
    for pair in samples.as_chunks::<2>().0 {
        out.push(pair[1]);
        out.push(pair[0]);
    }
    out
}

impl TransportStream {
    pub fn push(&mut self, data: &[u8]) -> Result<Vec<ElementaryFrame>> {
        let mut frames = Vec::new();
        for packet in data.as_chunks::<188>().0 {
            if packet[0] != 0x47 {
                bail!("Invalid MPEG-TS synchronization");
            }
            if packet[1] & 0x80 != 0 {
                self.discard();
                continue;
            }
            let pid = (u16::from(packet[1] & 31) << 8) | u16::from(packet[2]);
            let start = packet[1] & 0x40 != 0;
            let adaptation = (packet[3] >> 4) & 3;
            if adaptation == 0 || adaptation == 2 {
                continue;
            }
            let mut offset = 4;
            if adaptation == 3 {
                offset += 1 + usize::from(packet[4]);
                if offset > 188 {
                    bail!("Invalid MPEG-TS adaptation length");
                }
            }
            if offset == 188 {
                continue;
            }
            let payload = &packet[offset..];
            if pid == 0 && start {
                if let Some(section) = section(payload) {
                    if section.len() >= 12 && section[0] == 0 {
                        let end = section.len().saturating_sub(4);
                        for item in section[8..end].as_chunks::<4>().0 {
                            if item[0] != 0 || item[1] != 0 {
                                self.pmt_pid =
                                    Some((u16::from(item[2] & 31) << 8) | u16::from(item[3]));
                                break;
                            }
                        }
                    }
                }
            } else if Some(pid) == self.pmt_pid && start {
                if let Some(section) = section(payload) {
                    if section.len() >= 16 && section[0] == 2 {
                        let info = (usize::from(section[10] & 15) << 8) | usize::from(section[11]);
                        let mut cursor = 12 + info;
                        let end = section.len().saturating_sub(4);
                        while cursor + 5 <= end {
                            let kind = section[cursor];
                            let stream_pid = (u16::from(section[cursor + 1] & 31) << 8)
                                | u16::from(section[cursor + 2]);
                            let extra = (usize::from(section[cursor + 3] & 15) << 8)
                                | usize::from(section[cursor + 4]);
                            match kind {
                                0x1b => self.video_pid = Some(stream_pid),
                                // WFD/WIDI LPCM.
                                0x83 => self.audio_pid = Some(stream_pid),
                                // Known audio codecs we cannot play; the
                                // caller logs this once. Video continues.
                                0x03 | 0x04 | 0x0f | 0x11 | 0x81 | 0x84 | 0x86 | 0x87
                                    if self.audio_pid.is_none() =>
                                {
                                    self.unsupported_audio = Some(kind);
                                }
                                _ => {}
                            }
                            cursor += 5 + extra;
                        }
                    }
                }
            } else if Some(pid) == self.video_pid {
                for (bytes, discontinuity) in self.video.feed(
                    payload,
                    start,
                    packet[3] & 15,
                    4 * 1024 * 1024,
                    is_video_stream_id,
                    "H.264 video",
                )? {
                    frames.push(ElementaryFrame {
                        kind: FrameKind::Video,
                        bytes,
                        discontinuity,
                    });
                }
            } else if Some(pid) == self.audio_pid {
                // A malformed audio PES must not kill the video session:
                // drop it and keep going.
                match self.audio.feed(
                    payload,
                    start,
                    packet[3] & 15,
                    1024 * 1024,
                    is_audio_stream_id,
                    "LPCM audio",
                ) {
                    Ok(done) => {
                        for (bytes, discontinuity) in done {
                            if !self.audio_debug_done {
                                let prefix: Vec<String> = bytes
                                    .iter()
                                    .take(24)
                                    .map(|byte| format!("{byte:02x}"))
                                    .collect();
                                self.audio_debug_done = true;
                                self.audio_debug = Some(format!(
                                    "First audio PES payload: {} bytes, starts {}",
                                    bytes.len(),
                                    prefix.join(" ")
                                ));
                            }
                            let pcm = lpcm_to_le(&bytes);
                            if !pcm.is_empty() {
                                frames.push(ElementaryFrame {
                                    kind: FrameKind::Audio,
                                    bytes: pcm,
                                    discontinuity,
                                });
                            }
                        }
                    }
                    Err(_) => self.audio.discard(),
                }
            }
        }
        Ok(frames)
    }

    /// Stream type of an audio stream we cannot decode, if the PMT named
    /// one and no LPCM stream is present.
    pub fn unsupported_audio(&self) -> Option<u8> {
        self.unsupported_audio
    }

    /// One-line description of the first audio PES payload, for diagnostics.
    pub fn take_audio_debug(&mut self) -> Option<String> {
        self.audio_debug.take()
    }

    pub fn flush(&mut self) -> Result<Option<ElementaryFrame>> {
        Ok(self
            .video
            .finish(false, is_video_stream_id, "H.264 video")?
            .map(|(bytes, discontinuity)| ElementaryFrame {
                kind: FrameKind::Video,
                bytes,
                discontinuity,
            }))
    }

    pub fn discard(&mut self) {
        self.video.discard();
        self.audio.discard();
    }
}

fn section(payload: &[u8]) -> Option<&[u8]> {
    let start = 1 + usize::from(*payload.first()?);
    if start + 3 > payload.len() {
        return None;
    }
    let length =
        ((usize::from(payload[start + 1] & 15) << 8) | usize::from(payload[start + 2])) + 3;
    payload.get(start..start + length)
}

#[cfg(test)]
mod tests {
    use super::*;
    fn packet(pid: u16, start: bool, cc: u8, data: &[u8]) -> [u8; 188] {
        let mut p = [0xff; 188];
        p[0] = 0x47;
        p[1] = ((pid >> 8) as u8 & 31) | if start { 0x40 } else { 0 };
        p[2] = pid as u8;
        let padding = 184 - data.len();
        if padding > 0 {
            p[3] = 0x30 | cc;
            p[4] = (padding - 1) as u8;
            p[5..4 + padding].fill(0);
            p[4 + padding..].copy_from_slice(data);
        } else {
            p[3] = 0x10 | cc;
            p[4..].copy_from_slice(data);
        }
        p
    }
    #[test]
    fn complete_video_pes_is_not_delayed_until_another_frame() {
        let mut ts = TransportStream {
            video_pid: Some(0x1011),
            ..Default::default()
        };
        let pes = [0, 0, 1, 0xe0, 0, 9, 0x80, 0, 0, 0, 0, 1, 0x65, 0x88, 0x80];
        let result = ts.push(&packet(0x1011, true, 0, &pes)).unwrap();
        assert_eq!(result.len(), 1);
        assert_eq!(result[0].kind, FrameKind::Video);
        assert_eq!(result[0].bytes, &pes[9..]);
        assert!(ts.push(&packet(0x1011, true, 2, &pes)).unwrap()[0].discontinuity);
        assert!(!ts.push(&packet(0x1011, true, 3, &pes)).unwrap()[0].discontinuity);
    }
    #[test]
    fn continuity_loss_does_not_inject_a_partial_picture() {
        let mut ts = TransportStream {
            video_pid: Some(0x1011),
            ..Default::default()
        };
        ts.push(&packet(
            0x1011,
            true,
            0,
            &[0, 0, 1, 0xe0, 0, 0, 0x80, 0, 0, 0, 0, 1],
        ))
        .unwrap();
        assert!(ts
            .push(&packet(0x1011, false, 2, &[0x65, 1, 2]))
            .unwrap()
            .is_empty());
        assert!(ts.flush().unwrap().is_none());
    }
    #[test]
    fn unbounded_pes_keeps_discontinuity_until_the_next_complete_picture() {
        let mut ts = TransportStream {
            video_pid: Some(0x1011),
            ..Default::default()
        };
        let pes = [0, 0, 1, 0xe0, 0, 0, 0x80, 0, 0, 0, 0, 1, 0x65];
        assert!(ts.push(&packet(0x1011, true, 0, &pes)).unwrap().is_empty());
        assert!(ts.push(&packet(0x1011, true, 2, &pes)).unwrap().is_empty());
        let frames = ts.push(&packet(0x1011, true, 3, &pes)).unwrap();
        assert_eq!(frames.len(), 1);
        assert!(frames[0].discontinuity);
        assert!(!ts.flush().unwrap().unwrap().discontinuity);
    }
    #[test]
    fn lpcm_audio_pes_becomes_little_endian_pcm() {
        let mut ts = TransportStream {
            audio_pid: Some(0x1100),
            ..Default::default()
        };
        // PES header (9 bytes, no extension), 4-byte private-stream header,
        // then two big-endian stereo frames: L=0x0102 R=0x0304, L=0x0506
        // R=0x0708.
        let payload: [u8; 4 + 8] = [
            0xa0, 0x06, 0x00, 0x04, // private-stream header
            0x01, 0x02, 0x03, 0x04, 0x05, 0x06, 0x07, 0x08,
        ];
        let mut pes = vec![0, 0, 1, 0xbd, 0, (3 + payload.len()) as u8, 0x80, 0, 0];
        pes.extend_from_slice(&payload);
        let frames = ts.push(&packet(0x1100, true, 0, &pes)).unwrap();
        assert_eq!(frames.len(), 1);
        assert_eq!(frames[0].kind, FrameKind::Audio);
        assert_eq!(
            frames[0].bytes,
            [0x02, 0x01, 0x04, 0x03, 0x06, 0x05, 0x08, 0x07]
        );
        assert!(!frames[0].discontinuity);
    }
    #[test]
    fn audio_continuity_loss_drops_partial_pes_and_marks_next() {
        let mut ts = TransportStream {
            audio_pid: Some(0x1100),
            ..Default::default()
        };
        let payload: [u8; 4 + 4] = [0xa0, 0x06, 0x00, 0x04, 0, 1, 0, 2];
        let mut pes = vec![0, 0, 1, 0xbd, 0, (3 + payload.len()) as u8, 0x80, 0, 0];
        pes.extend_from_slice(&payload);
        // Start a PES, then lose a packet (cc jumps 0 -> 2) mid-stream.
        assert!(ts
            .push(&packet(0x1100, true, 0, &pes[..10]))
            .unwrap()
            .is_empty());
        assert!(ts
            .push(&packet(0x1100, false, 2, &pes[10..]))
            .unwrap()
            .is_empty());
        // Next complete PES plays and is marked discontinuous.
        let frames = ts.push(&packet(0x1100, true, 3, &pes)).unwrap();
        assert_eq!(frames.len(), 1);
        assert!(frames[0].discontinuity);
        assert_eq!(frames[0].bytes, [1, 0, 2, 0]);
    }
    #[test]
    fn pmt_names_lpcm_and_unsupported_audio() {
        // PAT pointing at PMT pid 0x100, PMT with H.264 + LPCM streams.
        let mut pat = vec![0x00, 0x00, 0xb0, 0x0d, 0, 1, 0xc1, 0, 0, 0, 1, 0xe1, 0x00];
        pat.extend_from_slice(&[0, 0, 0, 0]); // CRC, not checked
        let mut pmt = vec![
            0x00, 0x02, 0xb0, 0x17, 0, 1, 0xc1, 0, 0, 0xe1, 0x11, 0xf0, 0x00, // header
            0x1b, 0xe1, 0x11, 0xf0, 0x00, // video pid 0x111
            0x83, 0xe1, 0x12, 0xf0, 0x00, // LPCM pid 0x112
        ];
        pmt.extend_from_slice(&[0, 0, 0, 0]);
        let mut ts = TransportStream::default();
        let mut data = Vec::new();
        data.extend_from_slice(&packet(0, true, 0, &pat));
        data.extend_from_slice(&packet(0x100, true, 0, &pmt));
        ts.push(&data).unwrap();
        assert_eq!(ts.video_pid, Some(0x111));
        assert_eq!(ts.audio_pid, Some(0x112));
        assert_eq!(ts.unsupported_audio(), None);

        // AAC instead of LPCM is reported, not played.
        pmt[18] = 0x0f;
        let mut ts = TransportStream::default();
        let mut data = Vec::new();
        data.extend_from_slice(&packet(0, true, 0, &pat));
        data.extend_from_slice(&packet(0x100, true, 0, &pmt));
        ts.push(&data).unwrap();
        assert_eq!(ts.audio_pid, None);
        assert_eq!(ts.unsupported_audio(), Some(0x0f));
    }
}
