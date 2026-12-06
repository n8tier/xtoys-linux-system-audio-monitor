use byteorder::{LittleEndian, ReadBytesExt, WriteBytesExt};
use cpal::traits::{DeviceTrait, HostTrait, StreamTrait};
use rustfft::{num_complex::Complex, Fft, FftPlanner};
use serde::Serialize;
use serde_json::Value;
use std::collections::VecDeque;
use std::fs::OpenOptions;
use std::io::{self, Read, Write};
use std::sync::{Arc, Mutex};
use std::thread;
use std::time::{Duration, Instant};

fn log(msg: &str) {
    if let Ok(mut file) = OpenOptions::new()
        .create(true)
        .append(true)
        .open("/tmp/xtoys-slm.log")
    {
        let _ = writeln!(file, "{}", msg);
    }
}

const FFT_SIZE: usize = 2048;
const AUTOCORR_FFT_SIZE: usize = FFT_SIZE * 2;
const PREFERRED_SAMPLE_RATE: u32 = 44100;
const UPDATE_INTERVAL_MS: u64 = 33; // ~30 Hz
const RMS_NOISE_FLOOR: f32 = 0.005;

// Incoming messages are parsed from raw JSON Value directly

/// XToys Native Messaging protocol message
/// ALL outgoing messages use eventName + data format
#[derive(Debug, Serialize)]
struct XToysMessage {
    #[serde(rename = "eventName")]
    event_name: String,
    data: String,  // JSON-encoded string of the actual data
}

#[derive(Debug, Serialize)]
struct DeviceInfo {
    #[serde(rename = "deviceID")]
    device_id: String,
    #[serde(rename = "deviceName")]
    device_name: String,
    processes: Vec<ProcessInfo>,
}

#[derive(Debug, Serialize)]
struct ProcessInfo {
    #[serde(rename = "processID")]
    process_id: i32,
    #[serde(rename = "processName")]
    process_name: String,
}

// PeaksMessage and RangeMessage structs removed - using serde_json::json! instead

/// Shared audio data between audio thread and main thread
struct AudioData {
    left_samples: VecDeque<f32>,
    right_samples: VecDeque<f32>,
    left_peak: f32,
    right_peak: f32,
    sample_rate: u32,
}

impl AudioData {
    fn new() -> Self {
        Self {
            left_samples: VecDeque::with_capacity(FFT_SIZE),
            right_samples: VecDeque::with_capacity(FFT_SIZE),
            left_peak: 0.0,
            right_peak: 0.0,
            sample_rate: PREFERRED_SAMPLE_RATE,
        }
    }
}

/// Shared state for the application
struct AppState {
    monitoring: bool,
    audio_data: AudioData,
}

/// Read a Chrome Native Messaging message from stdin
fn read_message() -> io::Result<Option<Value>> {
    let mut stdin = io::stdin().lock();

    // Read 4-byte length prefix (little-endian)
    let length = match stdin.read_u32::<LittleEndian>() {
        Ok(len) => len as usize,
        Err(e) if e.kind() == io::ErrorKind::UnexpectedEof => return Ok(None),
        Err(e) => return Err(e),
    };

    if length == 0 || length > 1024 * 1024 {
        return Ok(None);
    }

    // Read JSON message
    let mut buffer = vec![0u8; length];
    stdin.read_exact(&mut buffer)?;

    let message: Value = serde_json::from_slice(&buffer)
        .map_err(|e| io::Error::new(io::ErrorKind::InvalidData, e))?;

    Ok(Some(message))
}

/// Send a Chrome Native Messaging message to stdout
fn send_message<T: Serialize>(message: &T) -> io::Result<()> {
    let json = serde_json::to_string(message)
        .map_err(|e| io::Error::new(io::ErrorKind::InvalidData, e))?;

    let mut stdout = io::stdout().lock();

    // Write 4-byte length prefix (little-endian)
    stdout.write_u32::<LittleEndian>(json.len() as u32)?;

    // Write JSON message
    stdout.write_all(json.as_bytes())?;
    stdout.flush()?;

    Ok(())
}

/// Reusable FFT-accelerated autocorrelation pitch detector (matches XToys's autoCorrelate)
struct FrequencyDetector {
    fft_forward: Arc<dyn Fft<f32>>,
    fft_inverse: Arc<dyn Fft<f32>>,
    buffer: Vec<Complex<f32>>,
}

impl FrequencyDetector {
    fn new() -> Self {
        let mut planner = FftPlanner::new();
        Self {
            fft_forward: planner.plan_fft_forward(AUTOCORR_FFT_SIZE),
            fft_inverse: planner.plan_fft_inverse(AUTOCORR_FFT_SIZE),
            buffer: vec![Complex::new(0.0, 0.0); AUTOCORR_FFT_SIZE],
        }
    }

    /// Estimate the dominant frequency (in Hz) of a single-channel audio window via autocorrelation.
    /// Returns 0.0 for silence or when no valid pitch period can be determined.
    fn detect_hz(&mut self, samples: &[f32], sample_rate: f32) -> f32 {
        let len = samples.len().min(FFT_SIZE);
        if len < 64 || !sample_rate.is_finite() || sample_rate <= 0.0 {
            return 0.0;
        }
        let samples = &samples[samples.len() - len..];

        // Remove DC offset and compute RMS + peak
        let mean = samples.iter().copied().sum::<f32>() / len as f32;
        if !mean.is_finite() {
            return 0.0;
        }
        let mut sum_sq = 0.0f32;
        let mut peak = 0.0f32;
        for &s in samples {
            let v = s - mean;
            sum_sq += v * v;
            peak = peak.max(v.abs());
        }
        let rms = (sum_sq / len as f32).sqrt();
        if !rms.is_finite() || rms < RMS_NOISE_FLOOR || peak <= 0.0 {
            return 0.0;
        }

        // Trim edges to near zero-crossing (same technique as XToys's autoCorrelate)
        let threshold = 0.2 * peak;
        let mut r1 = 0usize;
        for (i, &s) in samples.iter().enumerate().take(len / 2) {
            if (s - mean).abs() < threshold {
                r1 = i;
                break;
            }
        }
        let mut r2 = len - 1;
        for i in 1..(len / 2) {
            if (samples[len - i] - mean).abs() < threshold {
                r2 = len - i;
                break;
            }
        }
        let (start, end) = if r2 > r1 + 16 { (r1, r2) } else { (0, len) };
        let n = end - start;

        // Compute linear autocorrelation via zero-padded FFT (zero circular wrap-around since n <= FFT_SIZE)
        for (dst, &src) in self.buffer.iter_mut().zip(samples[start..end].iter()) {
            *dst = Complex::new(src - mean, 0.0);
        }
        for dst in &mut self.buffer[n..] {
            *dst = Complex::new(0.0, 0.0);
        }

        self.fft_forward.process(&mut self.buffer);
        for c in &mut self.buffer {
            *c = Complex::new(c.norm_sqr(), 0.0);
        }
        self.fft_inverse.process(&mut self.buffer);

        // Skip the initial downward slope from lag 0
        let mut d = 0usize;
        while d + 1 < n && self.buffer[d].re > self.buffer[d + 1].re {
            d += 1;
        }
        if d + 1 >= n {
            return 0.0;
        }

        // Find the strongest positive autocorrelation peak after the first dip
        let mut max_val = f32::NEG_INFINITY;
        let mut max_pos = 0usize;
        for i in d..n {
            let v = self.buffer[i].re;
            if v > max_val {
                max_val = v;
                max_pos = i;
            }
        }

        if max_pos == 0 || max_val <= 0.0 {
            return 0.0;
        }

        // Parabolic interpolation for sub-sample lag accuracy
        let mut t0 = max_pos as f32;
        if max_pos + 1 < n {
            let x1 = self.buffer[max_pos - 1].re;
            let x2 = self.buffer[max_pos].re;
            let x3 = self.buffer[max_pos + 1].re;
            let a = (x1 + x3 - 2.0 * x2) / 2.0;
            let b = (x3 - x1) / 2.0;
            if a.abs() > 1e-12 {
                t0 -= b / (2.0 * a);
            }
        }

        if !t0.is_finite() || t0 <= 0.0 {
            return 0.0;
        }

        let freq = sample_rate / t0;
        if freq.is_finite() && freq >= 0.0 && freq <= sample_rate / 2.0 {
            freq
        } else {
            0.0
        }
    }
}

/// Get list of available audio devices
fn get_audio_options() -> XToysMessage {
    // We present a single "System Audio" device that the user configures via pavucontrol
    // This is simpler than trying to enumerate all PipeWire sources
    let devices: Vec<DeviceInfo> = vec![
        DeviceInfo {
            device_id: "system-audio".to_string(),
            device_name: "System Audio (configure in pavucontrol)".to_string(),
            processes: vec![
                ProcessInfo {
                    process_id: 0,
                    process_name: "All Audio".to_string(),
                },
            ],
        },
    ];

    // Windows protocol: data is JSON-encoded string of device array
    XToysMessage {
        event_name: "options".to_string(),
        data: serde_json::to_string(&devices).unwrap_or_else(|_| "[]".to_string()),
    }
}

fn main() -> Result<(), Box<dyn std::error::Error>> {
    log("=== XToys SLM starting ===");

    // CRITICAL: Send version FIRST, before anything else
    // Windows binary does this in Application_Startup, website checks this version
    let version_msg = XToysMessage {
        event_name: "version".to_string(),
        data: "2.5.2".to_string(),
    };
    log(&format!("Sending version: {:?}", version_msg));
    if let Err(e) = send_message(&version_msg) {
        log(&format!("Failed to send version: {}", e));
        return Ok(());
    }

    // CRITICAL: Start message handling IMMEDIATELY before any audio setup
    // The extension sends "options" request right after connecting

    // Set up shared state (no audio yet)
    let state = Arc::new(Mutex::new(AppState {
        monitoring: false,
        audio_data: AudioData::new(),
    }));
    let state_main = Arc::clone(&state);

    // Channel for receiving actions from reader thread
    let (tx, rx) = std::sync::mpsc::channel::<String>();

    // Start reader thread IMMEDIATELY
    thread::spawn(move || {
        log("Reader thread started, waiting for messages...");
        loop {
            match read_message() {
                Ok(Some(msg)) => {
                    log(&format!("Received message: {}", msg));
                    if let Some(action) = msg.get("action").and_then(|a| a.as_str()) {
                        log(&format!("Action: {}", action));
                        let _ = tx.send(action.to_string());
                    } else {
                        log("No action field in message");
                    }
                }
                Ok(None) => {
                    log("Got None (EOF) - extension disconnected");
                    let _ = tx.send("__disconnect__".to_string());
                    break;
                }
                Err(e) => {
                    log(&format!("Read error: {}", e));
                    let _ = tx.send("__disconnect__".to_string());
                    break;
                }
            }
        }
        log("Reader thread exiting");
    });

    log("Ready for messages (audio not yet initialized)");

    // Audio stream - initialized lazily when monitoring starts
    let mut stream: Option<cpal::Stream> = None;
    let mut freq_detector = FrequencyDetector::new();
    let mut left_buf: Vec<f32> = Vec::with_capacity(FFT_SIZE);
    let mut right_buf: Vec<f32> = Vec::with_capacity(FFT_SIZE);
    let mut last_update = Instant::now();
    let mut running = true;

    while running {
        // Check for incoming messages (non-blocking)
        if let Ok(action) = rx.try_recv() {
            match action.as_str() {
                "options" => {
                    // Website requests device list - respond immediately (no audio needed)
                    let options = get_audio_options();
                    log(&format!("Sending options response: {}", serde_json::to_string(&options).unwrap_or_default()));
                    if send_message(&options).is_err() {
                        running = false;
                    }
                }
                "connect" | "startMonitoring" | "setProcess" => {
                    log(&format!("Starting monitoring (action: {})", action));

                    // Initialize audio if not already done
                    if stream.is_none() {
                        log("Initializing audio...");
                        match initialize_audio(Arc::clone(&state)) {
                            Ok(s) => {
                                stream = Some(s);
                                log("Audio initialized successfully");
                            }
                            Err(e) => {
                                log(&format!("Failed to initialize audio: {}", e));
                            }
                        }
                    }

                    let mut st = state_main.lock().unwrap();
                    st.monitoring = true;
                }
                "disconnect" | "stopMonitoring" => {
                    let mut st = state_main.lock().unwrap();
                    st.monitoring = false;
                }
                "__disconnect__" => {
                    running = false;
                }
                _ => {
                    log(&format!("Unknown action: {}", action));
                }
            }
        }

        // Send updates at regular intervals if monitoring
        let is_monitoring = {
            let st = state_main.lock().unwrap();
            st.monitoring
        };

        if is_monitoring && last_update.elapsed() >= Duration::from_millis(UPDATE_INTERVAL_MS) {
            let (left_peak, right_peak, sample_rate) = {
                let mut st = state_main.lock().unwrap();
                let lp = st.audio_data.left_peak;
                let rp = st.audio_data.right_peak;
                let sr = st.audio_data.sample_rate;

                left_buf.clear();
                left_buf.extend(st.audio_data.left_samples.iter().copied());
                right_buf.clear();
                right_buf.extend(st.audio_data.right_samples.iter().copied());

                // Reset peaks for next interval
                st.audio_data.left_peak = 0.0;
                st.audio_data.right_peak = 0.0;

                (lp, rp, sr)
            };

            // Send peaks message wrapped in XToysMessage (scale to 0-100)
            let peaks_inner = serde_json::json!({
                "type": "peaks",
                "1": (left_peak * 100.0).min(100.0),
                "2": (right_peak * 100.0).min(100.0),
            });
            let peaks_msg = XToysMessage {
                event_name: "update".to_string(),
                data: peaks_inner.to_string(),
            };

            if send_message(&peaks_msg).is_err() {
                running = false;
                continue;
            }

            // Send per-channel dominant frequency (Hz) wrapped in XToysMessage
            let left_hz = freq_detector.detect_hz(&left_buf, sample_rate as f32);
            let right_hz = freq_detector.detect_hz(&right_buf, sample_rate as f32);
            let hz_inner = serde_json::json!({
                "type": "hz",
                "1": left_hz,
                "2": right_hz,
            });
            let hz_msg = XToysMessage {
                event_name: "update".to_string(),
                data: hz_inner.to_string(),
            };

            if send_message(&hz_msg).is_err() {
                running = false;
                continue;
            }

            last_update = Instant::now();
        }

        // Small sleep to avoid busy-waiting
        thread::sleep(Duration::from_millis(1));
    }

    Ok(())
}

/// Initialize audio capture - called lazily when monitoring starts
fn initialize_audio(state: Arc<Mutex<AppState>>) -> Result<cpal::Stream, Box<dyn std::error::Error>> {
    let host = cpal::default_host();

    // Use default input device - user can configure via pavucontrol
    let device = host.default_input_device()
        .ok_or("No input device available")?;

    // Prefer F32 stereo (2ch), then mono (1ch), then fewest channels, matching PREFERRED_SAMPLE_RATE
    let supported_configs = device.supported_input_configs()?;
    let config = supported_configs
        .filter(|c| c.channels() >= 1)
        .max_by_key(|c| {
            let min_rate = c.min_sample_rate().0;
            let max_rate = c.max_sample_rate().0;
            let rate_score = if PREFERRED_SAMPLE_RATE >= min_rate && PREFERRED_SAMPLE_RATE <= max_rate {
                1_000_000i32
            } else {
                1_000_000i32 - (PREFERRED_SAMPLE_RATE as i32 - max_rate as i32).abs()
            };
            let channel_pref = match c.channels() {
                2 => 2u8,
                1 => 1u8,
                _ => 0u8,
            };
            (
                c.sample_format() == cpal::SampleFormat::F32,
                channel_pref,
                std::cmp::Reverse(c.channels()),
                rate_score,
            )
        })
        .ok_or("No suitable audio config")?;

    let sample_rate = if PREFERRED_SAMPLE_RATE >= config.min_sample_rate().0
        && PREFERRED_SAMPLE_RATE <= config.max_sample_rate().0
    {
        cpal::SampleRate(PREFERRED_SAMPLE_RATE)
    } else {
        config.max_sample_rate()
    };

    let channels = config.channels();
    let sample_format = config.sample_format();
    let device_name = device.name().unwrap_or_else(|_| "unknown".to_string());
    log(&format!(
        "Selected audio device='{}' channels={} sample_rate={} format={:?}",
        device_name, channels, sample_rate.0, sample_format
    ));

    {
        let mut st = state.lock().unwrap();
        st.audio_data.sample_rate = sample_rate.0;
    }

    let config = config.with_sample_rate(sample_rate).into();

    // Build audio stream
    let stream = device.build_input_stream(
        &config,
        move |data: &[f32], _: &cpal::InputCallbackInfo| {
            let mut st = state.lock().unwrap();
            if !st.monitoring {
                return;
            }

            // Process interleaved samples
            for chunk in data.chunks(channels as usize) {
                let left = chunk[0];
                let right = if channels >= 2 { chunk[1] } else { left };

                // Track peaks
                st.audio_data.left_peak = st.audio_data.left_peak.max(left.abs());
                st.audio_data.right_peak = st.audio_data.right_peak.max(right.abs());

                // Keep sliding window of the most recent FFT_SIZE samples per channel
                st.audio_data.left_samples.push_back(left);
                if st.audio_data.left_samples.len() > FFT_SIZE {
                    st.audio_data.left_samples.pop_front();
                }
                st.audio_data.right_samples.push_back(right);
                if st.audio_data.right_samples.len() > FFT_SIZE {
                    st.audio_data.right_samples.pop_front();
                }
            }
        },
        |err| {
            log(&format!("Audio stream error: {}", err));
        },
        None,
    )?;

    stream.play()?;

    Ok(stream)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn sine_wave(freq_hz: f32, sample_rate: f32, len: usize, amplitude: f32, dc: f32) -> Vec<f32> {
        (0..len)
            .map(|i| {
                dc + amplitude * (2.0 * std::f32::consts::PI * freq_hz * i as f32 / sample_rate).sin()
            })
            .collect()
    }

    #[test]
    fn detects_silence_as_zero() {
        let mut det = FrequencyDetector::new();
        let silence = vec![0.0f32; FFT_SIZE];
        assert_eq!(det.detect_hz(&silence, 44100.0), 0.0);

        let tiny_noise = sine_wave(440.0, 44100.0, FFT_SIZE, 0.001, 0.0);
        assert_eq!(det.detect_hz(&tiny_noise, 44100.0), 0.0);
    }

    #[test]
    fn detects_sine_frequencies_accurately() {
        let mut det = FrequencyDetector::new();
        for &sr in &[44100.0f32, 48000.0f32] {
            for &target_hz in &[60.0f32, 100.0, 220.0, 440.0, 1000.0, 4000.0] {
                let samples = sine_wave(target_hz, sr, FFT_SIZE, 0.5, 0.0);
                let detected = det.detect_hz(&samples, sr);
                let err = (detected - target_hz).abs();
                assert!(
                    err < target_hz * 0.02 + 1.0,
                    "sr={sr} target={target_hz} detected={detected} err={err}"
                );
            }
        }
    }

    #[test]
    fn detects_quiet_and_dc_offset_signals() {
        let mut det = FrequencyDetector::new();
        let samples = sine_wave(440.0, 44100.0, FFT_SIZE, 0.02, 0.35);
        let detected = det.detect_hz(&samples, 44100.0);
        assert!((detected - 440.0).abs() < 2.0, "detected={detected}");
    }

    #[test]
    fn handles_short_and_non_finite_inputs() {
        let mut det = FrequencyDetector::new();
        assert_eq!(det.detect_hz(&[0.5; 10], 44100.0), 0.0);
        assert_eq!(det.detect_hz(&[f32::NAN; FFT_SIZE], 44100.0), 0.0);
    }
}
