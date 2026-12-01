//! Plays a queue through the default WASAPI endpoint for a fixed time and prints render statistics.
//! Used to check playback continuity beside other load. Volume is forced to zero, and the
//! intended input is a digitally silent file, so nothing audible is produced.
//!
//! Usage: soak <silent-audio-file> <seconds>

use std::time::{Duration, Instant};

use an_playback::{Player, Settings, Track};

fn main() {
    let mut args = std::env::args().skip(1);
    let path = args.next().expect("usage: soak <silent-audio-file> <seconds>");
    let seconds: u64 = args.next().and_then(|s| s.parse().ok()).unwrap_or(60);

    let (player, events) = Player::new(Settings::default()).expect("open output");
    player.set_volume(0.0).expect("volume");
    player
        .load_queue((0..512).map(|_| Track::new(&path)).collect())
        .expect("queue");
    player.play().expect("play");

    let start = Instant::now();
    let mut last_print = Instant::now();
    let mut errors = 0u64;
    while start.elapsed() < Duration::from_secs(seconds) {
        while let Ok(event) = events.try_recv() {
            if let an_playback::Event::Error { error, .. } = event {
                errors += 1;
                eprintln!("error: {error}");
            }
        }
        if last_print.elapsed() >= Duration::from_secs(5) {
            print_stats(&player, start.elapsed(), errors);
            last_print = Instant::now();
        }
        std::thread::sleep(Duration::from_millis(50));
    }
    print_stats(&player, start.elapsed(), errors);
    player.stop().expect("stop");
}

fn print_stats(player: &Player, elapsed: Duration, errors: u64) {
    let s = player.stats();
    println!(
        "{{\"t\":{:.1},\"callbacks\":{},\"late\":{},\"max_late_ms\":{:.2},\"zero_padded_callbacks\":{},\"zero_padded_frames\":{},\"underruns\":{},\"errors\":{}}}",
        elapsed.as_secs_f64(),
        s.callbacks,
        s.late_callbacks,
        s.max_callback_lateness.as_secs_f64() * 1000.0,
        s.zero_padded_callbacks,
        s.zero_padded_frames,
        s.underruns,
        errors
    );
}
