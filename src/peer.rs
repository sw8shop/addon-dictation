//! Our end of the WebRTC connection of a call. The packets come and go through sw8shop, see `sw8_contract::voice`.

use crate::play::{FRAME, Player};
use anyhow::{Context, Result, bail};
#[cfg(unix)]
use std::os::unix::net::UnixStream;
use std::{
    collections::VecDeque,
    io::{BufReader, Read, Write},
    net::{IpAddr, Ipv6Addr, SocketAddr},
    path::Path,
    sync::{
        Arc, Condvar, Mutex,
        atomic::{AtomicBool, Ordering},
        mpsc,
    },
    thread,
    time::{Duration, Instant},
};
use str0m::{
    Candidate, Event, Input, Output, Rtc, RtcConfig,
    change::SdpOffer,
    media::{Direction, Frequency, MediaTime, Mid},
    net::{Protocol, Receive},
};
#[cfg(windows)]
use uds_windows::UnixStream;

const TICK: Duration = Duration::from_millis(20);
/// Older packets than these 10 would come too late.
const WAITING: usize = 10;

pub struct Peer {
    on: Arc<AtomicBool>,
    socket: UnixStream,
}

impl Peer {
    /// Answers the offer of a client. The sound of the user goes to `ears`, 16 kHz.
    pub fn start(
        offer: &str,
        socket: &Path,
        addresses: &[SocketAddr],
        player: Player,
        ears: mpsc::Sender<Vec<f32>>,
    ) -> Result<(String, Peer)> {
        let mut config = RtcConfig::new().clear_codecs();
        config.codec_config().enable_opus(true, false);
        let mut rtc = config.build(Instant::now());
        for address in addresses {
            rtc.add_local_candidate(Candidate::host(*address, "udp")?);
        }
        let offer = SdpOffer::from_sdp_string(offer).context("The offer of the call is wrong")?;
        let answer = rtc.sdp_api().accept_offer(offer)?.to_sdp_string();
        let socket = UnixStream::connect(socket).context("The connection of the call is gone")?;
        let on = Arc::new(AtomicBool::new(true));
        let peer = Peer { on: on.clone(), socket: socket.try_clone()? };
        let (packets, arrived) = mpsc::channel();
        let mut from = BufReader::new(socket.try_clone()?);
        // Both end when the socket closes.
        thread::spawn(move || while read(&mut from).is_ok_and(|packet| packets.send(packet).is_ok()) {});
        let queue = Queue::start(socket);
        thread::spawn(move || {
            first();
            // An error here is the end of this connection only. The client sees it and comes back with a new offer.
            let _ = run(rtc, &on, &arrived, &queue, &player, &ears);
            queue.close();
        });
        Ok((answer, peer))
    }
}

impl Drop for Peer {
    fn drop(&mut self) {
        self.on.store(false, Ordering::Relaxed);
        let _ = self.socket.shutdown(std::net::Shutdown::Both);
    }
}

struct Packet {
    at: Instant,
    other: SocketAddr,
    own: SocketAddr,
    bytes: Vec<u8>,
}

fn run(
    mut rtc: Rtc,
    on: &AtomicBool,
    arrived: &mpsc::Receiver<Packet>,
    queue: &Queue,
    player: &Player,
    ears: &mpsc::Sender<Vec<f32>>,
) -> Result<()> {
    let mut encoder = opus::Encoder::new(48_000, opus::Channels::Mono, opus::Application::Voip)?;
    encoder.set_bitrate(opus::Bitrate::Bits(48_000))?;
    // A lost packet is in the next one again, in a lower quality.
    encoder.set_inband_fec(true)?;
    encoder.set_packet_loss_perc(5)?;
    let mut decoder = opus::Decoder::new(16_000, opus::Channels::Mono)?;
    let mut mid: Option<Mid> = None;
    let mut began: Option<Instant> = None;
    let mut sent = 0;
    while on.load(Ordering::Relaxed) {
        let wake = match rtc.poll_output()? {
            Output::Transmit(packet) => {
                queue.push(frame(packet.destination, packet.source, &packet.contents)?);
                continue;
            }
            Output::Event(event) => {
                match event {
                    Event::MediaAdded(media) if media.direction != Direction::Inactive => {
                        mid = mid.or(Some(media.mid));
                    }
                    Event::Connected => began = Some(Instant::now()),
                    // A packet with nothing but padding is empty, and Opus would make up 120 ms for it.
                    Event::MediaData(data) if !data.data.is_empty() => {
                        // 120 ms, the longest packet of Opus
                        let mut sound = [0.0; 1920];
                        if let Ok(count) = decoder.decode_float(&data.data, &mut sound, false) {
                            let _ = ears.send(sound[..count].to_vec());
                        }
                    }
                    _ => {}
                }
                continue;
            }
            Output::Timeout(wake) => wake,
        };
        let now = Instant::now();
        let mut wake = wake;
        if let (Some(began), Some(mid)) = (began, mid) {
            let due = began + TICK * sent;
            if now >= due {
                let mut packet = [0; 1500];
                let size = encoder.encode_float(&player.next(), &mut packet)?;
                let writer = rtc.writer(mid).context("no sound goes out")?;
                let codec = writer.payload_params().next().context("no Opus")?.pt();
                let time = MediaTime::new(u64::from(sent) * FRAME as u64, Frequency::FORTY_EIGHT_KHZ);
                writer.write(codec, now, time, packet[..size].to_vec())?;
                sent += 1;
                continue;
            }
            wake = wake.min(due);
        }
        match arrived.recv_timeout(wake.saturating_duration_since(now)) {
            Ok(packet) => {
                // Anybody can send to the address, so what is no packet of this connection is nothing.
                let Ok(contents) = packet.bytes.as_slice().try_into() else { continue };
                let receive =
                    Receive { proto: Protocol::Udp, source: packet.other, destination: packet.own, contents };
                let input = Input::Receive(packet.at, receive);
                if rtc.accepts(&input) {
                    rtc.handle_input(input)?;
                }
            }
            Err(mpsc::RecvTimeoutError::Timeout) => rtc.handle_input(Input::Timeout(Instant::now()))?,
            Err(mpsc::RecvTimeoutError::Disconnected) => bail!("the connection is closed"),
        }
    }
    Ok(())
}

/// What waits for the socket. When it is slow, the oldest packets go.
#[derive(Clone, Default)]
struct Queue(Arc<(Mutex<Waiting>, Condvar)>);

#[derive(Default)]
struct Waiting {
    packets: VecDeque<Vec<u8>>,
    closed: bool,
}

impl Queue {
    fn start(mut socket: UnixStream) -> Queue {
        let queue = Queue::default();
        let from = queue.clone();
        thread::spawn(move || {
            first();
            let (lock, more) = &*from.0;
            loop {
                let mut waiting = lock.lock().expect("no thread panics with it");
                while waiting.packets.is_empty() && !waiting.closed {
                    waiting = more.wait(waiting).expect("no thread panics with it");
                }
                let Some(packet) = waiting.packets.pop_front() else { return };
                drop(waiting);
                if socket.write_all(&packet).is_err() {
                    return;
                }
            }
        });
        queue
    }

    fn push(&self, packet: Vec<u8>) {
        let mut waiting = self.0.0.lock().expect("no thread panics with it");
        if waiting.packets.len() == WAITING {
            waiting.packets.pop_front();
        }
        waiting.packets.push_back(packet);
        self.0.1.notify_one();
    }

    fn close(&self) {
        self.0.0.lock().expect("no thread panics with it").closed = true;
        self.0.1.notify_one();
    }
}

fn frame(other: SocketAddr, own: SocketAddr, bytes: &[u8]) -> Result<Vec<u8>> {
    let mut frame = u16::try_from(bytes.len())?.to_be_bytes().to_vec();
    for address in [other, own] {
        let ip = match address.ip() {
            IpAddr::V4(ip) => ip.to_ipv6_mapped(),
            IpAddr::V6(ip) => ip,
        };
        frame.extend(ip.octets());
        frame.extend(address.port().to_be_bytes());
    }
    frame.extend(bytes);
    Ok(frame)
}

fn read(from: &mut impl Read) -> Result<Packet> {
    let mut head = [0; 38];
    from.read_exact(&mut head)?;
    let two = |at: usize| u16::from_be_bytes([head[at], head[at + 1]]);
    let address = |at: usize| {
        let ip: [u8; 16] = std::array::from_fn(|i| head[at + i]);
        SocketAddr::new(Ipv6Addr::from(ip).to_canonical(), two(at + 16))
    };
    let mut bytes = vec![0; usize::from(two(0))];
    from.read_exact(&mut bytes)?;
    Ok(Packet { at: Instant::now(), other: address(2), own: address(20), bytes })
}

/// Before other work of the computer: a late packet is a hole in the sound.
fn first() {
    #[cfg(target_os = "macos")]
    // SAFETY: it changes only this thread. 0x21 is QOS_CLASS_USER_INTERACTIVE.
    unsafe {
        unsafe extern "C" {
            fn pthread_set_qos_class_self_np(class: u32, relative: i32) -> i32;
        }
        pthread_set_qos_class_self_np(0x21, 0);
    }
    #[cfg(windows)]
    // SAFETY: it changes only this thread. 15 is THREAD_PRIORITY_TIME_CRITICAL.
    unsafe {
        #[link(name = "kernel32")]
        unsafe extern "system" {
            fn GetCurrentThread() -> isize;
            fn SetThreadPriority(thread: isize, priority: i32) -> i32;
        }
        SetThreadPriority(GetCurrentThread(), 15);
    }
}
