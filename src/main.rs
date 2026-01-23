use byteorder::{LittleEndian, ReadBytesExt, WriteBytesExt};
use cpal::traits::{DeviceTrait, HostTrait, StreamTrait};
use rustfft::{num_complex::Complex, FftPlanner};
use serde::Serialize;
use serde_json::Value;
use std::io::{self, Read, Write};
use std::sync::{Arc, Mutex};
use std::thread;
use std::time::{Duration, Instant};
use std::fs::OpenOptions;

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
const SAMPLE_RATE: u32 = 44100;
const UPDATE_INTERVAL_MS: u64 = 33; // ~30 Hz

// Frequency band definitions (Hz)
const SUBBASS: (f32, f32) = (20.0, 60.0);
const BASS: (f32, f32) = (60.0, 250.0);
const LOW_MIDRANGE: (f32, f32) = (250.0, 500.0);
const MIDRANGE: (f32, f32) = (500.0, 2000.0);
const UPPER_MIDRANGE: (f32, f32) = (2000.0, 4000.0);
const PRESENCE: (f32, f32) = (4000.0, 6000.0);
const BRILLIANCE: (f32, f32) = (6000.0, 20000.0);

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
    left_samples: Vec<f32>,
    left_peak: f32,
    right_peak: f32,
}

impl AudioData {
    fn new() -> Self {
        Self {
            left_samples: Vec::with_capacity(FFT_SIZE),
            left_peak: 0.0,
            right_peak: 0.0,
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

/// Calculate the FFT bin index for a given frequency
fn freq_to_bin(freq: f32, sample_rate: f32, fft_size: usize) -> usize {
    let bin = (freq * fft_size as f32 / sample_rate).round() as usize;
    bin.min(fft_size / 2 - 1)
}

/// Calculate average magnitude for a frequency band
fn band_magnitude(fft_output: &[Complex<f32>], low_hz: f32, high_hz: f32, sample_rate: f32, fft_size: usize) -> f32 {
    let low_bin = freq_to_bin(low_hz, sample_rate, fft_size);
    let high_bin = freq_to_bin(high_hz, sample_rate, fft_size);

    if high_bin <= low_bin {
        return 0.0;
    }

    let mut sum = 0.0;
    for i in low_bin..=high_bin.min(fft_output.len() - 1) {
        sum += fft_output[i].norm();
    }

    sum / (high_bin - low_bin + 1) as f32
}

/// Compute frequency band magnitudes from samples
fn compute_frequency_bands(samples: &[f32]) -> (f32, f32, f32, f32, f32, f32, f32) {
    if samples.len() < FFT_SIZE {
        return (0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0);
    }

    // Prepare FFT input with Hann window
    let mut input: Vec<Complex<f32>> = samples.iter()
        .take(FFT_SIZE)
        .enumerate()
        .map(|(i, &s)| {
            // Hann window
            let window = 0.5 * (1.0 - (2.0 * std::f32::consts::PI * i as f32 / (FFT_SIZE - 1) as f32).cos());
            Complex::new(s * window, 0.0)
        })
        .collect();

    // Perform FFT
    let mut planner = FftPlanner::new();
    let fft = planner.plan_fft_forward(FFT_SIZE);
    fft.process(&mut input);

    // Normalize
    let norm_factor = 2.0 / FFT_SIZE as f32;
    for c in input.iter_mut() {
        *c *= norm_factor;
    }

    // Calculate band magnitudes and convert to 0-100 scale
    let scale = 200.0; // Scaling factor to get reasonable 0-100 values

    let sb = (band_magnitude(&input, SUBBASS.0, SUBBASS.1, SAMPLE_RATE as f32, FFT_SIZE) * scale).min(100.0);
    let ba = (band_magnitude(&input, BASS.0, BASS.1, SAMPLE_RATE as f32, FFT_SIZE) * scale).min(100.0);
    let lmr = (band_magnitude(&input, LOW_MIDRANGE.0, LOW_MIDRANGE.1, SAMPLE_RATE as f32, FFT_SIZE) * scale).min(100.0);
    let mr = (band_magnitude(&input, MIDRANGE.0, MIDRANGE.1, SAMPLE_RATE as f32, FFT_SIZE) * scale).min(100.0);
    let umr = (band_magnitude(&input, UPPER_MIDRANGE.0, UPPER_MIDRANGE.1, SAMPLE_RATE as f32, FFT_SIZE) * scale).min(100.0);
    let pr = (band_magnitude(&input, PRESENCE.0, PRESENCE.1, SAMPLE_RATE as f32, FFT_SIZE) * scale).min(100.0);
    let br = (band_magnitude(&input, BRILLIANCE.0, BRILLIANCE.1, SAMPLE_RATE as f32, FFT_SIZE) * scale).min(100.0);

    (sb, ba, lmr, mr, umr, pr, br)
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
            let (left_peak, right_peak, samples) = {
                let mut st = state_main.lock().unwrap();
                let lp = st.audio_data.left_peak;
                let rp = st.audio_data.right_peak;
                let samples = st.audio_data.left_samples.clone();

                // Reset peaks for next interval
                st.audio_data.left_peak = 0.0;
                st.audio_data.right_peak = 0.0;

                (lp, rp, samples)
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

            // Send frequency bands message wrapped in XToysMessage
            let (sb, ba, lmr, mr, umr, pr, br) = compute_frequency_bands(&samples);
            let range_inner = serde_json::json!({
                "type": "range",
                "sb": sb,
                "ba": ba,
                "lmr": lmr,
                "mr": mr,
                "umr": umr,
                "pr": pr,
                "br": br,
            });
            let range_msg = XToysMessage {
                event_name: "update".to_string(),
                data: range_inner.to_string(),
            };

            if send_message(&range_msg).is_err() {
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

    // Try to get a config close to our desired sample rate
    let supported_configs = device.supported_input_configs()?;
    let config = supported_configs
        .filter(|c| c.channels() >= 1)
        .max_by_key(|c| {
            let min_rate = c.min_sample_rate().0;
            let max_rate = c.max_sample_rate().0;
            if SAMPLE_RATE >= min_rate && SAMPLE_RATE <= max_rate {
                1000000
            } else {
                1000000 - (SAMPLE_RATE as i32 - max_rate as i32).abs()
            }
        })
        .ok_or("No suitable audio config")?;

    let sample_rate = if SAMPLE_RATE >= config.min_sample_rate().0 && SAMPLE_RATE <= config.max_sample_rate().0 {
        cpal::SampleRate(SAMPLE_RATE)
    } else {
        config.max_sample_rate()
    };

    let channels = config.channels();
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

                // Store samples for FFT (mono mix)
                let mono = (left + right) / 2.0;
                st.audio_data.left_samples.push(mono);

                // Keep buffer at FFT_SIZE
                if st.audio_data.left_samples.len() > FFT_SIZE * 2 {
                    st.audio_data.left_samples.drain(0..FFT_SIZE);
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
