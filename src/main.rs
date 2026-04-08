use rand::{RngExt, seq::IndexedRandom};
use std::time::Duration;

fn main() {
    fn sleep(secs: f32) {
        std::thread::sleep(Duration::from_secs_f32(secs));
    }

    fn label(str: &str) {
        println!("\x1b[H{str}");
    }

    // We should expect to see the gaussian curve take shape as the
    // number of balls dropped increases.
    for i in 0..6 {
        let balls = 10usize.pow(i);
        galton_board(balls).render(20, false);
        println!("\x1b[21;0H{}", balls);
        label("galton board");
        sleep(0.5);
    }

    let sixth = 1.0 / 6.0;
    let die = [
        (1, sixth),
        (2, sixth),
        (3, sixth),
        (4, sixth),
        (5, sixth),
        (6, sixth),
    ];
    // Here, again, as the number of samples increase, the gaussian
    // curve should emerge.
    for i in 0..6 {
        let dice = 10usize.pow(i);
        dice_sim(4, die, dice).render(20, false);
        println!("\x1b[21;0H{}", dice);
        label("dice sim uniform");
        sleep(0.5);
    }

    let weighted_die = [
        (1, 0.42),
        (2, 0.21),
        (3, 0.175),
        (4, 0.12),
        (5, 0.065),
        (6, 0.01),
    ];
    // But a die with a non-uniform distribution will not immediately
    // produce a gaussian curve, even with a high number of samples...
    dice_sim(4, weighted_die, 100_000).render(20, false);
    label("dice sim weighted, 4 die");
    sleep(2.0);
    // Until we take the sum of more die.
    dice_sim(32, weighted_die, 100_000).render(20, false);
    label("dice sim weighted, 32 die");
    sleep(2.0);

    // And the `true` distribution is computed by convolving the probability
    // distribution for n - 1 dies.
    dice_conv(4, weighted_die).render(20, false);
    label("dice convolution, 4 die");
    sleep(2.0);
    dice_conv(32, weighted_die).render(20, false);
    label("dice convolution, 32 die");
    sleep(2.0);

    let dist = dice_conv(32, weighted_die);
    dist.render(20, true);
    label("dice distribution stats, 32 die");
    println!("{}", dist.mean());
    println!("{}", dist.variance());
    println!("{}", dist.std());
}

impl Dist {
    /// The `expected value`, or weighted average.
    pub fn mean(&self) -> f32 {
        self.samples
            .iter()
            .zip(self.bins.iter())
            .fold(0.0, |mean, (s, v)| *s * *v + mean)
    }

    /// The `expected value` of the `squared deviations` from the mean.
    pub fn variance(&self) -> f32 {
        let mean = self.mean();
        self.samples
            .iter()
            .zip(self.bins.iter())
            .fold(0.0, |var, (s, v)| (*v - mean) * (*v - mean) * *s + var)
    }

    /// The standard deviation, or the square root of `variance`.
    pub fn std(&self) -> f32 {
        self.variance().sqrt()
    }
}

#[allow(unused)]
fn dice_conv(dice: usize, probs: [(usize, f32); 6]) -> Dist {
    fn conv(a: &[f32], b: &[f32]) -> Vec<f32> {
        let mut samples = vec![0.0; a.len() + b.len() - 1];
        for i in 0..a.len() {
            for j in 0..b.len() {
                samples[i + j] += a[i] * b[j];
            }
        }
        samples
    }

    let bins = (dice..=6 * dice).map(|i| i as f32).collect();
    let a = probs.iter().map(|(_, p)| *p).collect::<Vec<_>>();
    let mut samples = a.clone();
    for _ in 0..dice - 1 {
        samples = conv(&samples, &a);
    }

    Dist { samples, bins }
}

#[allow(unused)]
fn dice_sim(dice: usize, probs: [(usize, f32); 6], nsamples: usize) -> Dist {
    let mut rng = rand::rng();
    let bins = (dice..=6 * dice).map(|i| i as f32).collect();
    let mut samples = vec![0.0; 6 * dice - dice + 1];

    for _ in 0..nsamples {
        let sample = (0..dice)
            .map(|_| probs.choose_weighted(&mut rng, |(_, p)| *p).unwrap().0)
            .sum::<usize>();
        samples[sample - dice] += 1.0;
    }

    Dist { samples, bins }
}

#[allow(unused)]
fn galton_board(n: usize) -> Dist {
    let mut rng = rand::rng();
    let steps = 50;
    let buckets = steps as usize + 1;
    let mut samples = vec![0.0; buckets];
    for _ in 0..n {
        let mut diff = 0;
        for _ in 0..steps {
            if rng.random_bool(0.5) {
                diff -= 1;
            } else {
                diff += 1;
            }
        }
        samples[(steps / 2 + diff / 2) as usize] += 1.0;
    }
    let bins = (0..buckets).map(|i| i as f32).collect();
    Dist { samples, bins }
}

pub struct Dist {
    samples: Vec<f32>,
    bins: Vec<f32>,
}

impl Dist {
    pub fn render(&self, height: usize, labels: bool) {
        assert!(self.samples.iter().copied().all(f32::is_sign_positive));
        assert_eq!(self.samples.len(), self.bins.len());
        print!("\x1b[2J");
        let max = self.samples.iter().fold(0.0, |max, s| s.max(max));
        for (col, (sample, bin)) in self.samples.iter().zip(self.bins.iter()).enumerate() {
            for y in 0..height {
                if y as f32 / ((height - 1) as f32) < *sample / max {
                    print!("\x1b[{};{}HX", (height - y - 1), (col + 1) * 2);
                }
            }
            if labels {
                print!("\x1b[{};{}H{}", height + 1, (col + 1) * 2, bin);
            }
        }
        println!();
    }
}
