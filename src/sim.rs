//! The simulator, in two modes that must agree.
//!
//! # Why two modes
//!
//! The case for neuromorphic hardware is that a spiking network does almost nothing almost all of
//! the time, so a machine that only pays for the "something" wins. That is an empirical claim about
//! a workload, and it is usually asserted rather than measured.
//!
//! [`Mode::Clocked`] updates every neuron on every tick, the way a dense simulator does.
//! [`Mode::EventDriven`] updates a neuron only on the ticks when a spike reaches it, jumping it
//! across the quiet interval in one step. Both write into the same [`Ledger`], so the difference
//! between them is a count — [`Ledger::idle_fraction`] — rather than a claim. On a sparse network
//! that fraction is most of the work, and on a busy one it is not, and the point of having both
//! modes is that you find out which without being told.
//!
//! # The two modes are required to agree, and that is tested
//!
//! Jumping a neuron across quiet ticks is only legal for a model whose state composes across an
//! interval, which is what [`Neuron::EXACT_OVER_GAPS`] declares. [`Sim::new`] **refuses** to build
//! an event-driven simulation of a model that lacks it, rather than producing spike times that
//! depend on which ticks happened to be quiet. For models that have it,
//! `the_two_modes_produce_the_same_spike_train` runs the same network both ways and compares the
//! trains spike for spike.
//!
//! One honest caveat on that agreement: membrane potentials match to floating-point noise, not bit
//! for bit. `exp(-dt/τ)` applied `k` times and `exp(-k·dt/τ)` applied once are equal as real numbers
//! and differ in the last place as `f64`. Spike *times* are identical because a potential would have
//! to sit within ~1e-16 V of threshold for that difference to change a comparison; if you build a
//! network that does sit there, the modes can disagree by one tick and the test above is where you
//! will see it.
//!
//! # Exact spike timing
//!
//! A tick-based update decides once per tick whether a neuron has reached threshold, so every
//! inter-spike interval is rounded UP to a whole number of ticks and every rate is biased low — by
//! 17% for a cell whose true interval is 3.3 ticks. [`Sim::with_exact_timing`] switches both modes
//! to [`Neuron::step_counted`], which for a model with [`Neuron::EXACT_TIMING`] solves for the
//! crossing inside the tick: a driven neuron then fires `⌊(T + t_ref)/isi⌋` times in `T` seconds
//! whatever the tick, more than one spike can fall in a tick, and each is posted to the network.
//!
//! What this does NOT change is WHEN a spike arrives. Deliveries stay on the tick grid — a spike
//! emitted anywhere inside tick `t` reaches its targets at tick `t + 1 + delay` — so exact timing
//! here repairs the spike COUNT (the rate) and leaves the delivery jitter of up to one tick where
//! it was. The two modes still agree spike for spike, and
//! `the_two_modes_agree_with_exact_timing` is the test; the event-driven catch-up walks a
//! refractory period tick by tick, because the refractory clock's rounding depends on how the
//! interval was cut, and jumps only the quiet remainder.
//!
//! # What the ledger counts, and what a real chip would count instead
//!
//! Here, one delivery is one synaptic operation and one weight fetch, because this implementation
//! reads a weight at the moment it delivers. A chip that fetches a presynaptic neuron's whole
//! outgoing row on the spike would record the same totals; one that caches rows across ticks would
//! record fewer fetches than operations, and one that re-reads a row per target would record more.
//! The two counters are kept separate so that a device model can say which it is.

use crate::ledger::Ledger;
use crate::net::Net;
use crate::neuron::Neuron;
use crate::spike::{Spike, Train};

/// How the simulator spends its time.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Mode {
    /// Update every neuron on every tick. Simple, obviously correct, and the reference the other
    /// mode is checked against.
    Clocked,
    /// Update a neuron only on ticks when a spike reaches it, jumping it across the quiet interval.
    ///
    /// Legal only for models where [`Neuron::EXACT_OVER_GAPS`] holds.
    EventDriven,
}

/// Why a simulation could not be built.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum SimError {
    /// [`Mode::EventDriven`] was asked for with a neuron model that cannot be jumped across a gap.
    NotExactOverGaps,
    /// [`Sim::with_exact_timing`] was asked of a model that cannot resolve a spike inside a tick.
    NoExactTiming,
    /// The tick is not a positive, finite number of seconds.
    BadTick,
    /// The neuron count did not match the network's.
    WrongNeuronCount {
        /// How many neurons were supplied.
        got: usize,
        /// How many the network expects.
        want: usize,
    },
}

impl core::fmt::Display for SimError {
    fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        match self {
            Self::NotExactOverGaps => f.write_str(
                "this neuron model is not exact over gaps, so event-driven simulation of it would \
                 change its spike times; use Mode::Clocked",
            ),
            Self::NoExactTiming => f.write_str(
                "this neuron model cannot resolve a spike inside a tick, so a simulation of it \
                 cannot keep exact spike counts",
            ),
            Self::BadTick => f.write_str("the tick must be a positive, finite number of seconds"),
            Self::WrongNeuronCount { got, want } => {
                write!(f, "{got} neurons supplied for a network of {want}")
            }
        }
    }
}

/// See the note on [`crate::net::NetError`]: a library error has to be able to cross a
/// `Box<dyn Error>` boundary or its callers reach for `.unwrap()`.
impl std::error::Error for SimError {}

/// A spiking network being stepped forward in time.
#[derive(Debug, Clone)]
pub struct Sim<N: Neuron> {
    /// The connectivity.
    pub net: Net,
    /// Per-neuron state, in one contiguous allocation.
    pub neurons: Vec<N>,
    /// Tick length in seconds.
    pub dt: f64,
    /// Which way this simulation spends its time.
    pub mode: Mode,
    /// Exact counts of everything that happened. Price it with [`crate::ledger::Prices`].
    pub ledger: Ledger,
    /// Ticks elapsed in the current episode. The next call to [`Sim::step`] processes this tick.
    ///
    /// [`Sim::new`] and [`Sim::episode_start`] set this to zero. [`Sim::reset_state`] leaves it
    /// where it is.
    pub t: u64,
    /// Identity of the current episode. [`Sim::new`] starts at zero. [`Sim::episode_start`]
    /// advances it. [`Sim::reset_state`] does not.
    pub epoch: u64,
    /// Nanosecond stamp of tick 0. Unset until [`Sim::episode_start`]. [`Sim::reset_state`]
    /// leaves it.
    pub origin_ns: Option<u64>,
    /// Integer scheduling period in nanoseconds. Unset until [`Sim::episode_start`].
    /// [`Sim::reset_state`] leaves it. Once set, [`require_forward_product`] has required
    /// `((period_ns as f64) * 1e-9).to_bits()` to equal `dt.to_bits()`.
    pub period_ns: Option<u64>,
    /// Pending synaptic deliveries, indexed `(tick % ring.len())`.
    ///
    /// A ring rather than a sorted queue: delivery ticks are bounded above by
    /// `t + net.max_delay`, so the whole future fits in `max_delay + 1` buckets and insertion is
    /// O(1) with no comparisons. A priority queue would be the obvious structure and would spend
    /// its time keeping an order nothing needs.
    ring: Vec<Vec<(u32, f64)>>,
    /// Volts arriving at each neuron on the tick being processed.
    inject: Vec<f64>,
    /// Neurons with something arriving this tick, so event-driven mode does not scan.
    touched: Vec<u32>,
    /// For each neuron, the tick its state is current as of.
    as_of: Vec<u64>,
    /// Whether neurons are advanced by [`Neuron::step_counted`]. See [`Sim::with_exact_timing`].
    exact_timing: bool,
}

impl<N: Neuron> Sim<N> {
    /// Build a simulation.
    ///
    /// # Errors
    ///
    /// [`SimError::WrongNeuronCount`] if `neurons.len()` does not match `net.n`, or
    /// [`SimError::NotExactOverGaps`] if [`Mode::EventDriven`] was asked for with a model that
    /// cannot legally be jumped across quiet ticks.
    pub fn new(net: Net, neurons: Vec<N>, dt: f64, mode: Mode) -> Result<Self, SimError> {
        if neurons.len() != net.n {
            return Err(SimError::WrongNeuronCount { got: neurons.len(), want: net.n });
        }
        if mode == Mode::EventDriven && !N::EXACT_OVER_GAPS {
            return Err(SimError::NotExactOverGaps);
        }
        let n = net.n;
        let ring_len = net.max_delay as usize + 1;
        Ok(Self {
            net,
            neurons,
            dt,
            mode,
            ledger: Ledger::default(),
            t: 0,
            epoch: 0,
            origin_ns: None,
            period_ns: None,
            ring: vec![Vec::new(); ring_len],
            inject: vec![0.0; n],
            touched: Vec::new(),
            as_of: vec![0; n],
            exact_timing: false,
        })
    }

    /// Resolve spikes INSIDE the tick: a neuron may fire more than once in a tick, no interval is
    /// rounded up to the grid, and spike counts stop depending on `dt`. See the module
    /// documentation for what this does and does not change.
    ///
    /// # Errors
    ///
    /// [`SimError::NoExactTiming`] for a model without [`Neuron::EXACT_TIMING`];
    /// [`SimError::BadTick`] for a tick the exact solvers would refuse on every step.
    pub fn with_exact_timing(mut self) -> Result<Self, SimError> {
        if !N::EXACT_TIMING {
            return Err(SimError::NoExactTiming);
        }
        if !(self.dt > 0.0) || !self.dt.is_finite() {
            return Err(SimError::BadTick);
        }
        self.exact_timing = true;
        Ok(self)
    }

    /// Whether this simulation resolves spikes inside the tick.
    #[must_use]
    pub fn exact_timing(&self) -> bool {
        self.exact_timing
    }

    /// Advance neuron `i` one tick and append it to `fired` once per spike.
    fn advance(&mut self, i: usize, ext: f64, fired: &mut Vec<u32>) {
        let count = if self.exact_timing {
            self.neurons[i]
                .step_counted(self.dt, ext)
                .unwrap_or_else(|| panic!("neuron {i} refused a step under external current {ext}"))
        } else {
            u32::from(self.neurons[i].step(self.dt, ext))
        };
        for _ in 0..count {
            fired.push(i as u32);
        }
    }

    /// Advance one tick. `external` is a per-neuron input current in amperes, or empty for none.
    ///
    /// Returns the neurons that fired on this tick — with exact timing, once for EACH spike, so a
    /// neuron that fired twice in the tick appears twice.
    ///
    /// # Panics
    ///
    /// If [`Sim::try_step`] refuses. A half-length current vector and a tick that cannot schedule
    /// `t + 1 + max_delay` are both refusals. Call [`Sim::try_step`] when the inputs are not
    /// already known to be in range. With exact timing, a neuron that refuses the step still
    /// panics: a non-finite external current is what makes it do that.
    pub fn step(&mut self, external: &[f64]) -> Vec<u32> {
        self.try_step(external).unwrap_or_else(|err| panic!("{err}"))
    }

    /// [`Sim::step`] that returns the refusal instead of panicking.
    ///
    /// The check that `t + 1 + max_delay` fits in a `u64` runs before any neuron or ring slot is
    /// touched. A refusal leaves the membrane, the ring, `t`, the epoch and the ledger as they
    /// were. The ring address is `tick % ring_len` in `u64`. That modulus is the slot, not a wrap
    /// of the tick.
    ///
    /// # Errors
    ///
    /// [`TimebaseError::BadExternal`] when `external` is neither empty nor `net.n` long.
    /// [`TimebaseError::DelayPastRing`] when a stored delay exceeds `net.max_delay`.
    /// [`TimebaseError::Overflow`] when this tick cannot schedule its longest delay.
    pub fn try_step(&mut self, external: &[f64]) -> Result<Vec<u32>, TimebaseError> {
        self.revalidate_public_clock()?;
        if !(external.is_empty() || external.len() == self.net.n) {
            return Err(TimebaseError::BadExternal { got: external.len(), want: self.net.n });
        }
        if self.net.delay.iter().any(|&d| d > self.net.max_delay) {
            return Err(TimebaseError::DelayPastRing);
        }
        // Fail closed before the membrane moves. Every synapse delay is at most max_delay.
        let next_t = delivery_step(self.t, 0)?;
        let _horizon = delivery_step(self.t, self.net.max_delay)?;

        // ---- 1. collect what arrives this tick -------------------------------------------------
        let slot = ring_slot(self.t, self.ring.len());
        self.touched.clear();
        let deliveries = core::mem::take(&mut self.ring[slot]);
        for &(post, w) in &deliveries {
            let p = post as usize;
            if self.inject[p] == 0.0 {
                self.touched.push(post);
            }
            self.inject[p] += w;
            // One delivery is one operation AND one weight read. See the module doc for the device
            // models where those two counts come apart.
            self.ledger.syn_ops += 1;
            self.ledger.syn_fetches += 1;
        }
        self.ring[slot] = deliveries;
        self.ring[slot].clear();

        // A neuron with an external current is driven even with no synaptic input.
        if !external.is_empty() {
            for i in 0..self.net.n {
                if external[i] != 0.0 && self.inject[i] == 0.0 && !self.touched.contains(&(i as u32))
                {
                    self.touched.push(i as u32);
                }
            }
        }

        // ---- 2. update ------------------------------------------------------------------------
        let mut fired = Vec::new();
        match self.mode {
            Mode::Clocked => {
                for i in 0..self.net.n {
                    let driven = self.inject[i] != 0.0
                        || (!external.is_empty() && external[i] != 0.0);
                    if driven {
                        self.ledger.neuron_updates_driven += 1;
                    } else {
                        self.ledger.neuron_updates_idle += 1;
                    }
                    let ext = if external.is_empty() { 0.0 } else { external[i] };
                    self.neurons[i].bump(self.inject[i]);
                    self.advance(i, ext, &mut fired);
                    self.as_of[i] = next_t;
                }
            }
            Mode::EventDriven => {
                let mut touched = core::mem::take(&mut self.touched);
                // Sorted so that `fired` comes out in neuron order, matching the clocked mode's
                // output exactly. Without this the two modes would produce the same SET of spikes
                // in a different ORDER, and the equivalence test would compare unequal vectors of
                // equal content — a failure that reads as a physics bug and is a bookkeeping one.
                touched.sort_unstable();
                for &idx in &touched {
                    let i = idx as usize;
                    self.catch_up(i);
                    self.ledger.neuron_updates_driven += 1;
                    let ext = if external.is_empty() { 0.0 } else { external[i] };
                    self.neurons[i].bump(self.inject[i]);
                    self.advance(i, ext, &mut fired);
                    self.as_of[i] = next_t;
                }
                self.touched = touched;
            }
        }

        // ---- 3. post the spikes forward -------------------------------------------------------
        let ring_len = self.ring.len();
        for &src in &fired {
            self.ledger.spikes_out += 1;
            for (post, w, d) in self.net.out_of(src as usize) {
                let when = next_t
                    .checked_add(u64::from(d))
                    .ok_or(TimebaseError::Overflow { step: self.t, delay: d })?;
                self.ring[ring_slot(when, ring_len)].push((post, w));
            }
        }

        for &idx in &self.touched {
            self.inject[idx as usize] = 0.0;
        }
        if self.mode == Mode::Clocked {
            self.inject.iter_mut().for_each(|x| *x = 0.0);
        }
        self.t = next_t;
        Ok(fired)
    }

    /// Open the next episode at tick zero and install a scheduling period.
    ///
    /// Neurons return to rest and the delivery ring is cleared. The epoch advances by one and
    /// `t` becomes zero. `origin_ns` and `period_ns` are stored. `dt` is not rewritten: it stays
    /// the value from [`Sim::new`], and the call refuses unless those bits equal
    /// [`nominal_seconds`] of `period_ns`. The operation ledger is kept. [`Sim::reset_state`] does
    /// not do any of this. A neuron reset is not a new episode.
    ///
    /// # Errors
    ///
    /// [`TimebaseError::InexactPeriod`] when `period_ns > 2^53`.
    /// [`TimebaseError::BadPeriod`] when `period_ns` is zero or its nominal seconds are not a
    /// finite positive `f64`. [`TimebaseError::DtPeriodMismatch`] when `dt` bits differ from that
    /// product. [`TimebaseError::EpochOverflow`] when the epoch is already `u64::MAX`. Nothing is
    /// changed on any refusal.
    pub fn episode_start(&mut self, origin_ns: u64, period_ns: u64) -> Result<u64, TimebaseError> {
        require_forward_product(self.dt.to_bits(), period_ns)?;
        let next = self.epoch.checked_add(1).ok_or(TimebaseError::EpochOverflow)?;
        self.epoch = next;
        self.t = 0;
        self.origin_ns = Some(origin_ns);
        self.period_ns = Some(period_ns);
        for n in &mut self.neurons {
            n.reset();
        }
        for r in &mut self.ring {
            r.clear();
        }
        self.inject.iter_mut().for_each(|x| *x = 0.0);
        self.as_of.iter_mut().for_each(|x| *x = 0);
        self.touched.clear();
        Ok(next)
    }

    /// Accept an event only when its epoch is the current one and its step is inside the ring.
    ///
    /// # Errors
    ///
    /// [`TimebaseError::StaleEpoch`] when the epochs differ. Otherwise the errors of
    /// [`accept_event_step`].
    pub fn accept_event(&self, epoch: u64, step: u64) -> Result<(), TimebaseError> {
        if epoch != self.epoch {
            return Err(TimebaseError::StaleEpoch { event: epoch, clock: self.epoch });
        }
        accept_event_step(step, self.t, self.net.max_delay)
    }

    /// Bring neuron `i` forward from the tick it is current as of to the current tick.
    ///
    /// Splits the jump at the end of any refractory period, **rounded up to a tick boundary**, so
    /// that the neuron resumes integrating on exactly the tick the clocked mode would have resumed
    /// it. The rounding is what makes the two modes agree: the clocked loop decrements the
    /// refractory counter once per tick, so a neuron is refractory for `ceil(t_ref / dt)` ticks
    /// whatever `t_ref` is, and jumping to the exact real-valued end of the period would let the
    /// event-driven run start up to one tick early.
    fn catch_up(&mut self, i: usize) {
        let gap = self.t.saturating_sub(self.as_of[i]);
        if gap == 0 {
            return;
        }
        let gap_s = gap as f64 * self.dt;
        let r = self.neurons[i].refractory_left();
        if self.exact_timing {
            // The exact solvers keep the refractory clock in seconds and serve it as
            // `min(remaining, step)`, so how much is left after k ticks depends — in the last
            // place — on whether it was subtracted k times or once. A remainder of 4e-19 s is
            // enough to make a neuron ignore a delivery the clocked run accepted. So the refractory
            // part of the gap is walked tick by tick, the same subtractions in the same order as
            // the clocked mode, and only the quiet remainder is jumped.
            let mut left = gap;
            while left > 0 && self.neurons[i].refractory_left() > 0.0 {
                let _ = self.neurons[i].step_counted(self.dt, 0.0);
                left -= 1;
            }
            if left > 0 {
                let _ = self.neurons[i].step_counted(left as f64 * self.dt, 0.0);
            }
        } else if r > 0.0 {
            let r_ticks = (r / self.dt).ceil().min(gap as f64);
            let r_s = r_ticks * self.dt;
            self.neurons[i].step(r_s, 0.0);
            let rest = gap_s - r_s;
            if rest > 0.0 {
                self.neurons[i].step(rest, 0.0);
            }
        } else {
            self.neurons[i].step(gap_s, 0.0);
        }
        // A quiet interval cannot produce a spike in a model whose resting potential is below
        // threshold, which is why the jump is legal at all. The return value of the steps above is
        // therefore discarded deliberately rather than by oversight, and this is the note saying so.
        self.as_of[i] = self.t;
    }

    /// Run for `ticks` ticks with a constant external current, recording every spike.
    ///
    /// `external` is empty or `net.n` long, as in [`Sim::step`].
    ///
    /// # Panics
    ///
    /// As [`Sim::step`].
    pub fn run(&mut self, ticks: u64, external: &[f64]) -> Train {
        let mut train = Train::new();
        for _ in 0..ticks {
            let t = self.t;
            for src in self.step(external) {
                train.push(Spike { t, source: src });
            }
        }
        train
    }

    /// Read every neuron's membrane potential, charging the ledger for the readout.
    ///
    /// In event-driven mode this first brings every neuron up to the current tick, because a
    /// neuron that has not been touched for a thousand ticks holds a stale potential and reporting
    /// it would be reporting the past.
    ///
    /// Charged rather than free because on real hardware it is not free, and in the sibling crate
    /// five hand-written collection loops each reported their readback as exactly zero — which on
    /// one endpoint was 98.9% of the answer's energy.
    pub fn read_potentials(&mut self) -> Vec<f64> {
        if self.mode == Mode::EventDriven {
            for i in 0..self.net.n {
                self.catch_up(i);
            }
        }
        self.ledger.reads += self.net.n as u64;
        self.neurons.iter().map(Neuron::potential).collect()
    }

    /// Reset every neuron and clear the pending deliveries, keeping the ledger and the clock.
    ///
    /// The ledger survives because it is a record of what the hardware did, and a run that resets
    /// its network halfway through still paid for the first half. `t` and [`Sim::epoch`] survive
    /// for the same reason: clearing a membrane is not the start of an episode. Call
    /// [`Sim::episode_start`] for a new epoch at tick zero.
    pub fn reset_state(&mut self) {
        for n in &mut self.neurons {
            n.reset();
        }
        for r in &mut self.ring {
            r.clear();
        }
        self.inject.iter_mut().for_each(|x| *x = 0.0);
        self.as_of.iter_mut().for_each(|x| *x = self.t);
        self.touched.clear();
    }

    /// Re-read the public `dt`, `origin_ns`, and `period_ns` before a step mutates anything.
    ///
    /// The fields stay public. A later write is not trusted: either both schedule fields are
    /// unset, or both are set and `dt` bits equal `((period_ns as f64) * 1e-9).to_bits()`.
    /// There is no stored validity bit. A period above [`MAX_EXACT_PERIOD_NS`] is
    /// [`TimebaseError::InexactPeriod`], including a value written after [`Sim::episode_start`].
    ///
    /// # Errors
    ///
    /// [`TimebaseError::InexactPeriod`] when `period_ns > 2^53`.
    /// [`TimebaseError::DtPeriodMismatch`] when the schedule is only half installed or the
    /// forward product does not match `dt`. [`TimebaseError::BadPeriod`] when `period_ns` is
    /// zero or its nominal seconds are not usable. [`TimebaseError::BadDt`] when `dt` is not
    /// finite and positive.
    pub fn revalidate_public_clock(&self) -> Result<(), TimebaseError> {
        match (self.origin_ns, self.period_ns) {
            (None, None) => Ok(()),
            (Some(_), Some(period)) => require_forward_product(self.dt.to_bits(), period),
            (None, Some(period)) => {
                let nominal = nominal_seconds(period)?;
                Err(TimebaseError::DtPeriodMismatch {
                    dt_bits: self.dt.to_bits(),
                    period_ns: period,
                    nominal_bits: nominal.to_bits(),
                })
            }
            (Some(_), None) => Err(TimebaseError::DtPeriodMismatch {
                dt_bits: self.dt.to_bits(),
                period_ns: 0,
                nominal_bits: 0,
            }),
        }
    }
}

/// Why an integer step cannot be shared with another time base.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum TimebaseError {
    /// `dt` was not finite and strictly positive.
    BadDt,
    /// Two `dt` values differ in their `f64` bits.
    Mismatch {
        /// Bits of the left-hand `dt`.
        left: u64,
        /// Bits of the right-hand `dt`.
        right: u64,
    },
    /// `step + 1 + delay` does not fit in a `u64`.
    Overflow {
        /// Tick the spike was emitted on.
        step: u64,
        /// Synaptic delay in ticks.
        delay: u32,
    },
    /// An event's step is earlier than the clock step that would accept it.
    Late {
        /// Event step.
        event_step: u64,
        /// Clock step.
        clock_step: u64,
    },
    /// An event's step is past the delivery horizon `clock_step + max_delay`.
    BeyondHorizon {
        /// Event step.
        event_step: u64,
        /// Last step the ring can hold.
        horizon: u64,
    },
    /// A spike line is not in `(t, source)` order, or its tick is not the receipt step.
    Unordered,
    /// `external` was neither empty nor one current per neuron.
    BadExternal {
        /// Entries supplied.
        got: usize,
        /// Neurons in the network.
        want: usize,
    },
    /// A synapse delay is larger than `Net::max_delay`, so the ring cannot hold it.
    DelayPastRing,
    /// The event names an episode other than the one the clock is in.
    StaleEpoch {
        /// Epoch on the event.
        event: u64,
        /// Epoch on the clock.
        clock: u64,
    },
    /// The episode counter is already `u64::MAX`.
    EpochOverflow,
    /// The scheduling period is zero, or `period_ns as f64 * 1e-9` is not finite and positive.
    BadPeriod,
    /// `dt` bits are not `((period_ns as f64) * 1e-9).to_bits()`. Envelope v1 has no ratio exemption.
    DtPeriodMismatch {
        /// Bits of the dynamics step.
        dt_bits: u64,
        /// Scheduling period, nanoseconds.
        period_ns: u64,
        /// Bits of the forward product.
        nominal_bits: u64,
    },
    /// `tick * period_ns` does not fit in a `u64`.
    ScheduleOverflow {
        /// Episode tick.
        tick: u64,
        /// Scheduling period, nanoseconds.
        period_ns: u64,
    },
    /// `control_period / sim_dt` is not an integer number of ticks that multiplies back to the
    /// same `control_period` bits.
    AmbiguousRate,
    /// `action_index * ticks_per_action` does not fit in a `u64`.
    ActionOverflow {
        /// Action index.
        action: u64,
        /// Exact ticks between actions.
        ticks_per_action: u64,
    },
    /// A bind was asked for with no envelope, or the clock has no period and origin.
    MissingEpoch,
    /// The envelope version, the step duration, or the `t0` grid does not match.
    OffGrid,
    /// The clock origin or period is not the envelope's.
    AmbiguousEpoch,
    /// `period_ns > 2^53`. `2^53` itself is an exact `f64` and is accepted.
    InexactPeriod,
    /// An episode line is not one of the canonical keys.
    UnknownLine,
    /// A canonical episode line is absent.
    MissingLine,
    /// A canonical episode line appears twice.
    DuplicateLine,
    /// A canonical episode line is not in header order.
    ReorderedLine,
}

/// Largest scheduling period whose integer is a distinct `f64`.
///
/// `period_ns > MAX_EXACT_PERIOD_NS` is [`TimebaseError::InexactPeriod`]. The check is a
/// bound, not `(period_ns as f64) as u64 == period_ns`: that cast saturates, so `u64::MAX`
/// would compare equal after the round trip and would be accepted.
pub const MAX_EXACT_PERIOD_NS: u64 = 1 << 53;

/// Refuse a scheduling period that is not an exact `f64` integer.
///
/// # Errors
///
/// [`TimebaseError::InexactPeriod`] when `period_ns > 2^53`.
pub fn require_exact_period(period_ns: u64) -> Result<(), TimebaseError> {
    if period_ns > MAX_EXACT_PERIOD_NS {
        Err(TimebaseError::InexactPeriod)
    } else {
        Ok(())
    }
}

impl core::fmt::Display for TimebaseError {
    fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        match self {
            Self::BadDt => f.write_str("dt must be finite and strictly positive"),
            Self::Mismatch { left, right } => {
                write!(f, "dt bits {left:016x} and {right:016x} are different time bases")
            }
            Self::Overflow { step, delay } => {
                write!(f, "delivery of step {step} delay {delay} overflows u64")
            }
            Self::Late { event_step, clock_step } => {
                write!(f, "event step {event_step} is late for clock step {clock_step}")
            }
            Self::BeyondHorizon { event_step, horizon } => {
                write!(f, "event step {event_step} is past horizon {horizon}")
            }
            Self::Unordered => f.write_str("spike lines are not in (t, source) order"),
            Self::BadExternal { got, want } => {
                write!(f, "external current has {got} entries for {want} neurons")
            }
            Self::DelayPastRing => {
                f.write_str("a synapse delay is longer than the delivery ring")
            }
            Self::StaleEpoch { event, clock } => {
                write!(f, "event epoch {event} is not clock epoch {clock}")
            }
            Self::EpochOverflow => f.write_str("the episode counter is already u64::MAX"),
            Self::BadPeriod => {
                f.write_str("the scheduling period is zero or its nominal seconds are not usable")
            }
            Self::DtPeriodMismatch { dt_bits, period_ns, nominal_bits } => write!(
                f,
                "dt bits {dt_bits:016x} are not the forward product of {period_ns} ns ({nominal_bits:016x})"
            ),
            Self::ScheduleOverflow { tick, period_ns } => {
                write!(f, "tick {tick} times {period_ns} ns overflows u64")
            }
            Self::AmbiguousRate => {
                f.write_str("control period is not an exact integer number of simulation ticks")
            }
            Self::ActionOverflow { action, ticks_per_action } => {
                write!(f, "action {action} times {ticks_per_action} ticks overflows u64")
            }
            Self::MissingEpoch => f.write_str("a bind needs an envelope and a clock period and origin"),
            Self::OffGrid => f.write_str("the envelope version, step duration, or t0 grid does not match"),
            Self::AmbiguousEpoch => f.write_str("the clock origin or period is not the envelope"),
            Self::InexactPeriod => f.write_str("the scheduling period is above 2^53 and is not an exact f64"),
            Self::UnknownLine => f.write_str("an episode line is not a canonical key"),
            Self::MissingLine => f.write_str("a canonical episode line is missing"),
            Self::DuplicateLine => f.write_str("a canonical episode line is repeated"),
            Self::ReorderedLine => f.write_str("a canonical episode line is out of order"),
        }
    }
}

impl std::error::Error for TimebaseError {}

/// Seconds for an integer step: one multiply, `step as f64 * dt`.
///
/// # Errors
///
/// [`TimebaseError::BadDt`] when `dt` is not finite and strictly positive.
pub fn step_seconds(step: u64, dt: f64) -> Result<f64, TimebaseError> {
    if !(dt.is_finite() && dt > 0.0) {
        return Err(TimebaseError::BadDt);
    }
    Ok(step as f64 * dt)
}

/// Accept a shared `dt` only when both values are finite, positive, and the same `f64` bits.
///
/// # Errors
///
/// [`TimebaseError::BadDt`] or [`TimebaseError::Mismatch`].
pub fn same_dt(left: f64, right: f64) -> Result<(), TimebaseError> {
    if !(left.is_finite() && left > 0.0) {
        return Err(TimebaseError::BadDt);
    }
    if left.to_bits() != right.to_bits() {
        return Err(TimebaseError::Mismatch { left: left.to_bits(), right: right.to_bits() });
    }
    Ok(())
}

/// Tick on which [`Sim::step`] posts a spike emitted at `step` with synaptic delay `delay`.
///
/// The implemented rule is `step + 1 + delay`.
///
/// # Errors
///
/// [`TimebaseError::Overflow`] when the sum does not fit in a `u64`.
pub fn delivery_step(step: u64, delay: u32) -> Result<u64, TimebaseError> {
    step.checked_add(1)
        .and_then(|t| t.checked_add(u64::from(delay)))
        .ok_or(TimebaseError::Overflow { step, delay })
}

/// Refuse an event that is late or past `clock_step + max_delay`.
///
/// A step equal to `clock_step` is on time. This is the acceptance rule for an external event
/// joining a [`Sim`] whose ring spans `max_delay` ticks. [`crate::spike::Train::push`] separately
/// panics when a recorded spike goes backwards.
///
/// # Errors
///
/// [`TimebaseError::Late`] or [`TimebaseError::BeyondHorizon`].
pub fn accept_event_step(event_step: u64, clock_step: u64, max_delay: u32) -> Result<(), TimebaseError> {
    if event_step < clock_step {
        return Err(TimebaseError::Late { event_step, clock_step });
    }
    let horizon = clock_step.checked_add(u64::from(max_delay)).ok_or(TimebaseError::Overflow {
        step: clock_step,
        delay: max_delay,
    })?;
    if event_step > horizon {
        return Err(TimebaseError::BeyondHorizon { event_step, horizon });
    }
    Ok(())
}

/// How many simulation ticks one control action spans.
///
/// The ratio `control_period / sim_dt` must be an integer `k >= 1`, and `k as f64 * sim_dt` must
/// be the same bits as `control_period`. Anything else, including a ratio that is almost an
/// integer, is [`TimebaseError::AmbiguousRate`].
///
/// # Errors
///
/// [`TimebaseError::BadDt`] or [`TimebaseError::AmbiguousRate`].
pub fn ticks_per_action(control_period: f64, sim_dt: f64) -> Result<u64, TimebaseError> {
    if !(control_period.is_finite() && control_period > 0.0 && sim_dt.is_finite() && sim_dt > 0.0)
    {
        return Err(TimebaseError::BadDt);
    }
    let q = control_period / sim_dt;
    if !q.is_finite() || q < 1.0 || q.fract() != 0.0 {
        return Err(TimebaseError::AmbiguousRate);
    }
    let k = q as u64;
    let back = (k as f64) * sim_dt;
    if (k as f64).to_bits() != q.to_bits() || back.to_bits() != control_period.to_bits() {
        return Err(TimebaseError::AmbiguousRate);
    }
    Ok(k)
}

/// Episode-local tick of action `action_index` when each action lasts `ticks_per_action` ticks.
///
/// Action 0 is tick 0, the start of the episode. The product is checked.
///
/// # Errors
///
/// [`TimebaseError::AmbiguousRate`] when `ticks_per_action` is zero.
/// [`TimebaseError::ActionOverflow`] when the product does not fit in a `u64`.
pub fn action_tick(action_index: u64, ticks_per_action: u64) -> Result<u64, TimebaseError> {
    if ticks_per_action == 0 {
        return Err(TimebaseError::AmbiguousRate);
    }
    action_index
        .checked_mul(ticks_per_action)
        .ok_or(TimebaseError::ActionOverflow { action: action_index, ticks_per_action })
}

fn ring_slot(tick: u64, ring_len: usize) -> usize {
    (tick % ring_len as u64) as usize
}

/// One simulation tick, named twice and accepted only when those names have the same `f64` bits.
///
/// `dt_bits` is the canonical step used by membrane arithmetic (`step as f64 * dt`).
/// `period_ns` is the scheduling period: tick `n` is `n * period_ns` nanoseconds after
/// the episode origin, in integer arithmetic. [`nominal_seconds`] is
/// `period_ns as f64 * 1e-9`. [`Schedule::try_new`] stores the caller's `dt` bits only when
/// they equal that product. The product is not required to round-trip to `period_ns`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Schedule {
    /// `dt.to_bits()`. Simulation authority.
    pub dt_bits: u64,
    /// Scheduling period in nanoseconds. Scheduling authority.
    pub period_ns: u64,
}

impl Schedule {
    /// Pair a canonical `dt` with a scheduling period.
    ///
    /// The stored bits are `dt.to_bits()`. The call does not replace `dt` with the forward
    /// product. A pair whose bits differ is refused.
    ///
    /// # Errors
    ///
    /// [`TimebaseError::BadDt`] when `dt` is not finite and positive.
    /// [`TimebaseError::BadPeriod`] when [`nominal_seconds`] refuses `period_ns`.
    /// [`TimebaseError::DtPeriodMismatch`] when the bits differ.
    pub fn try_new(dt: f64, period_ns: u64) -> Result<Self, TimebaseError> {
        if !(dt.is_finite() && dt > 0.0) {
            return Err(TimebaseError::BadDt);
        }
        require_forward_product(dt.to_bits(), period_ns)?;
        Ok(Self { dt_bits: dt.to_bits(), period_ns })
    }

    /// The canonical step, recovered from [`Schedule::dt_bits`].
    #[must_use]
    pub fn dt(self) -> f64 {
        f64::from_bits(self.dt_bits)
    }

    /// Integer nanoseconds from episode tick 0 to `tick`. This product does not use `dt`.
    ///
    /// # Errors
    ///
    /// [`TimebaseError::ScheduleOverflow`] when the product does not fit in a `u64`.
    pub fn elapsed_ns(self, tick: u64) -> Result<u64, TimebaseError> {
        tick.checked_mul(self.period_ns).ok_or(TimebaseError::ScheduleOverflow {
            tick,
            period_ns: self.period_ns,
        })
    }
}

/// Nominal seconds of one scheduling period: `period_ns as f64 * 1e-9`.
///
/// This is the conversion in ferromotion `nominal_seconds`, read at
/// `f12ba04d25b943870fd950aa1ce8412764c44c13` (the same formula as
/// `c78d0516f0593350582f311003db4e176c654b09`). It is deterministic. It does not round-trip
/// through nanoseconds: the bits of a 1000 ns period are `0x3eb0c6f7a0b5ed8e`, and the bits of
/// the literal `1e-6` are `0x3eb0c6f7a0b5ed8d`. [`require_forward_product`] is what demands
/// those product bits equal the canonical `dt`. A period above [`MAX_EXACT_PERIOD_NS`] is
/// refused before the cast, because `(period_ns as f64) as u64` saturates at `u64::MAX`.
///
/// # Errors
///
/// [`TimebaseError::BadPeriod`] when `period_ns` is zero or the product is not finite and
/// positive. [`TimebaseError::InexactPeriod`] when `period_ns > 2^53`.
pub fn nominal_seconds(period_ns: u64) -> Result<f64, TimebaseError> {
    if period_ns == 0 {
        return Err(TimebaseError::BadPeriod);
    }
    require_exact_period(period_ns)?;
    let seconds = (period_ns as f64) * 1e-9;
    if !seconds.is_finite() || seconds <= 0.0 {
        return Err(TimebaseError::BadPeriod);
    }
    Ok(seconds)
}

/// Integer stamp `origin_ns + tick * period_ns`.
///
/// # Errors
///
/// [`TimebaseError::BadPeriod`] when `period_ns` is zero.
/// [`TimebaseError::ScheduleOverflow`] when the product or the sum does not fit in a `u64`.
pub fn tick_stamp_ns(origin_ns: u64, period_ns: u64, tick: u64) -> Result<u64, TimebaseError> {
    if period_ns == 0 {
        return Err(TimebaseError::BadPeriod);
    }
    let delta = tick.checked_mul(period_ns).ok_or(TimebaseError::ScheduleOverflow {
        tick,
        period_ns,
    })?;
    origin_ns.checked_add(delta).ok_or(TimebaseError::ScheduleOverflow { tick, period_ns })
}

/// Require `dt_bits == ((period_ns as f64) * 1e-9).to_bits()`.
///
/// This is ferromotion `require_default_mapping`, read at
/// `f12ba04d25b943870fd950aa1ce8412764c44c13`. Envelope v1 has no ratio field. The comparison
/// does not cast the product back to nanoseconds. [`Schedule::try_new`] and [`Sim::episode_start`]
/// both call it, and neither rewrites `dt` to force a match. A later write to the public clock
/// fields is rechecked by [`bind_v2_timestamps`], which does not write the clock and does not
/// read `tick` as authorization.
///
/// # Errors
///
/// [`TimebaseError::BadDt`] when `dt_bits` is not a finite positive `f64`.
/// [`TimebaseError::InexactPeriod`] when `period_ns > 2^53`.
/// [`TimebaseError::BadPeriod`] when [`nominal_seconds`] refuses `period_ns`.
/// [`TimebaseError::DtPeriodMismatch`] when the bits differ.
pub fn require_forward_product(dt_bits: u64, period_ns: u64) -> Result<(), TimebaseError> {
    let dt = f64::from_bits(dt_bits);
    if !(dt.is_finite() && dt > 0.0) {
        return Err(TimebaseError::BadDt);
    }
    require_exact_period(period_ns)?;
    let nominal = nominal_seconds(period_ns)?;
    if dt_bits != nominal.to_bits() {
        return Err(TimebaseError::DtPeriodMismatch {
            dt_bits,
            period_ns,
            nominal_bits: nominal.to_bits(),
        });
    }
    Ok(())
}

/// Envelope version this crate binds. Ferromotion envelope v1 has no ratio field.
pub const EPISODE_ENVELOPE_VERSION: u32 = 1;

/// Private episode envelope. A struct literal cannot skip [`EpisodeEnvelope::try_new`].
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct EpisodeEnvelope {
    version: u32,
    epoch: u64,
    dt_bits: u64,
    period_ns: u64,
    origin_ns: u64,
}

impl EpisodeEnvelope {
    /// Build version-1 envelope. `period_ns > 2^53` is [`TimebaseError::InexactPeriod`].
    ///
    /// # Errors
    ///
    /// [`TimebaseError::OffGrid`] when `version` is not 1.
    /// [`TimebaseError::InexactPeriod`] when `period_ns > 2^53`.
    /// [`TimebaseError::BadPeriod`] or [`TimebaseError::DtPeriodMismatch`] from
    /// [`require_forward_product`].
    pub fn try_new(
        version: u32,
        epoch: u64,
        dt_bits: u64,
        period_ns: u64,
        origin_ns: u64,
    ) -> Result<Self, TimebaseError> {
        if version != EPISODE_ENVELOPE_VERSION {
            return Err(TimebaseError::OffGrid);
        }
        require_forward_product(dt_bits, period_ns)?;
        Ok(Self { version, epoch, dt_bits, period_ns, origin_ns })
    }

    /// Envelope version.
    #[must_use]
    pub fn version(&self) -> u32 {
        self.version
    }
    /// Episode identity.
    #[must_use]
    pub fn epoch(&self) -> u64 {
        self.epoch
    }
    /// `dt` bits stored with the envelope.
    #[must_use]
    pub fn dt_bits(&self) -> u64 {
        self.dt_bits
    }
    /// Scheduling period, nanoseconds.
    #[must_use]
    pub fn period_ns(&self) -> u64 {
        self.period_ns
    }
    /// Nanosecond stamp of tick 0.
    #[must_use]
    pub fn origin_ns(&self) -> u64 {
        self.origin_ns
    }

    /// Canonical text. The header is `ferromorphic-episode 1`, then `version`, `epoch`,
    /// `dt_bits` as 16 lowercase hex digits, `period_ns`, and `origin_ns`, in that order.
    #[must_use]
    pub fn to_text(&self) -> String {
        format!(
            "ferromorphic-episode 1\nversion {}\nepoch {}\ndt_bits {:016x}\nperiod_ns {}\norigin_ns {}\n",
            self.version, self.epoch, self.dt_bits, self.period_ns, self.origin_ns
        )
    }

    /// Parse [`EpisodeEnvelope::to_text`] and pass the fields through [`EpisodeEnvelope::try_new`].
    ///
    /// A missing, duplicate, unknown, or reordered line is refused before the numeric checks.
    /// `try_new` then refuses a version other than 1, a period above `2^53`, and a `dt` that is
    /// not the forward product of the period.
    ///
    /// # Errors
    ///
    /// [`TimebaseError::MissingLine`], [`TimebaseError::DuplicateLine`],
    /// [`TimebaseError::UnknownLine`], or [`TimebaseError::ReorderedLine`] for the text.
    /// [`TimebaseError::BadDt`] when a value is not the canonical decimal or 16-digit hex.
    /// The variants of [`EpisodeEnvelope::try_new`] for a well-formed record that fails the clock.
    pub fn from_text(text: &str) -> Result<Self, TimebaseError> {
        const KEYS: [&str; 5] = ["version", "epoch", "dt_bits", "period_ns", "origin_ns"];
        let mut lines = text.lines();
        let header = lines.next().ok_or(TimebaseError::MissingLine)?;
        if header != "ferromorphic-episode 1" {
            return Err(TimebaseError::UnknownLine);
        }
        let mut values = [""; 5];
        let mut at = 0usize;
        for line in lines {
            if line.is_empty() {
                return Err(TimebaseError::UnknownLine);
            }
            let (key, rest) = line.split_once(' ').ok_or(TimebaseError::UnknownLine)?;
            if at >= KEYS.len() {
                return Err(if KEYS.contains(&key) {
                    TimebaseError::DuplicateLine
                } else {
                    TimebaseError::UnknownLine
                });
            }
            if key != KEYS[at] {
                return Err(if KEYS[..at].contains(&key) {
                    TimebaseError::DuplicateLine
                } else if KEYS[at + 1..].contains(&key) {
                    TimebaseError::ReorderedLine
                } else {
                    TimebaseError::UnknownLine
                });
            }
            if rest.is_empty() || rest.contains(' ') {
                return Err(TimebaseError::BadDt);
            }
            values[at] = rest;
            at += 1;
        }
        if at != KEYS.len() {
            return Err(TimebaseError::MissingLine);
        }
        let version: u32 = values[0].parse().map_err(|_| TimebaseError::BadDt)?;
        let epoch: u64 = values[1].parse().map_err(|_| TimebaseError::BadDt)?;
        let hex = values[2];
        if hex.len() != 16 || !hex.bytes().all(|b| b.is_ascii_hexdigit() && !b.is_ascii_uppercase()) {
            return Err(TimebaseError::BadDt);
        }
        let dt_bits = u64::from_str_radix(hex, 16).map_err(|_| TimebaseError::BadDt)?;
        let period_ns: u64 = values[3].parse().map_err(|_| TimebaseError::BadDt)?;
        let origin_ns: u64 = values[4].parse().map_err(|_| TimebaseError::BadDt)?;
        Self::try_new(version, epoch, dt_bits, period_ns, origin_ns)
    }
}

/// Public clock values copied for one bind. `tick` is recorded and is not authorization.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct ClockSnapshot {
    /// Episode identity.
    pub epoch: u64,
    /// Current tick. Bind does not read this as permission.
    pub tick: u64,
    /// `dt.to_bits()`.
    pub dt_bits: u64,
    /// Scheduling period, if an episode has been started.
    pub period_ns: Option<u64>,
    /// Origin of tick 0, if an episode has been started.
    pub origin_ns: Option<u64>,
}

impl<N: crate::neuron::Neuron> Sim<N> {
    /// Canonical bytes of the clock, the mode, `exact_timing`, the ledger counters, the delivery
    /// ring, `inject`, `touched`, and `as_of`.
    ///
    /// It does not include [`Sim::net`] or [`Sim::neurons`], and that meaning is fixed: bind and
    /// receipt hashes are taken over exactly these bytes. [`Sim::full_state_bytes`] is the
    /// versioned export that adds the net and every neuron, and [`Sim::from_full_state`] restores
    /// from it. The ring is in slot order, and deliveries inside a slot stay in insertion
    /// order. `touched` stays in its current order.
    ///
    /// Layout, all little-endian: `dt` bits, mode (`0` clocked, `1` event), `t`, `epoch`, a
    /// presence byte and the value for `origin_ns` and again for `period_ns`, `exact_timing` as
    /// `0` or `1`, then `syn_ops`, `syn_fetches`, `neuron_updates_idle`, `neuron_updates_driven`,
    /// `spikes_out`, `reads`. Then the ring: slot count, and for each slot its delivery count and
    /// each delivery as `post: u32` then weight bits. Then `inject` length and bits, `touched`
    /// length and the `u32` indexes, `as_of` length and the ticks.
    ///
    /// The same state produces the same bytes. Nothing in here calls `mul_add`.
    #[must_use]
    pub fn state_bytes(&self) -> Vec<u8> {
        let mut out = Vec::new();
        let push_u64 = |out: &mut Vec<u8>, value: u64| out.extend(value.to_le_bytes());
        let push_u32 = |out: &mut Vec<u8>, value: u32| out.extend(value.to_le_bytes());
        push_u64(&mut out, self.dt.to_bits());
        out.push(match self.mode {
            Mode::Clocked => 0,
            Mode::EventDriven => 1,
        });
        push_u64(&mut out, self.t);
        push_u64(&mut out, self.epoch);
        match self.origin_ns {
            Some(value) => {
                out.push(1);
                push_u64(&mut out, value);
            }
            None => out.push(0),
        }
        match self.period_ns {
            Some(value) => {
                out.push(1);
                push_u64(&mut out, value);
            }
            None => out.push(0),
        }
        out.push(u8::from(self.exact_timing));
        for value in [
            self.ledger.syn_ops,
            self.ledger.syn_fetches,
            self.ledger.neuron_updates_idle,
            self.ledger.neuron_updates_driven,
            self.ledger.spikes_out,
            self.ledger.reads,
        ] {
            push_u64(&mut out, value);
        }
        push_u64(&mut out, self.ring.len() as u64);
        for slot in &self.ring {
            push_u64(&mut out, slot.len() as u64);
            for (post, weight) in slot {
                push_u32(&mut out, *post);
                push_u64(&mut out, weight.to_bits());
            }
        }
        push_u64(&mut out, self.inject.len() as u64);
        for value in &self.inject {
            push_u64(&mut out, value.to_bits());
        }
        push_u64(&mut out, self.touched.len() as u64);
        for index in &self.touched {
            push_u32(&mut out, *index);
        }
        push_u64(&mut out, self.as_of.len() as u64);
        for tick in &self.as_of {
            push_u64(&mut out, *tick);
        }
        out
    }

    /// Copy the public clock. The copy is not a validity cache.
    #[must_use]
    pub fn clock_snapshot(&self) -> ClockSnapshot {
        ClockSnapshot {
            epoch: self.epoch,
            tick: self.t,
            dt_bits: self.dt.to_bits(),
            period_ns: self.period_ns,
            origin_ns: self.origin_ns,
        }
    }
}

/// Revalidate an untrusted snapshot against an envelope.
///
/// This is a pure validator. It does not stamp, store, or mutate the simulator, the envelope,
/// or the snapshot. Stamping a step's spikes is only [`StepReceipt::from_step`].
/// `n_action_steps == 0` still runs every check and then returns `Ok(())` without a stamp.
/// `clock.tick` is read and is not authorization. A period above `2^53` on the envelope, the
/// snapshot, or `step_duration_ns` is [`TimebaseError::InexactPeriod`].
///
/// # Errors
///
/// [`TimebaseError::MissingEpoch`] when the envelope is absent or the clock has no period and
/// origin. [`TimebaseError::OffGrid`] for a bad version, a zero envelope period, a step
/// duration that is not the period, or a `t0` off the grid. [`TimebaseError::InexactPeriod`]
/// when a period exceeds `2^53`. [`TimebaseError::StaleEpoch`] when the identities differ.
/// [`TimebaseError::AmbiguousEpoch`] when origin or period differ.
/// [`TimebaseError::Mismatch`] when `dt` bits differ. [`TimebaseError::DtPeriodMismatch`]
/// when the envelope fails the forward product. [`TimebaseError::ScheduleOverflow`] when a
/// stamp does not fit in `u64`.
pub fn bind_v2_timestamps(
    t0_ns: u64,
    step_duration_ns: u64,
    n_action_steps: u32,
    envelope: Option<EpisodeEnvelope>,
    clock: &ClockSnapshot,
) -> Result<(), TimebaseError> {
    let Some(envelope) = envelope else {
        return Err(TimebaseError::MissingEpoch);
    };
    if envelope.version() != EPISODE_ENVELOPE_VERSION || envelope.period_ns() == 0 {
        return Err(TimebaseError::OffGrid);
    }
    require_forward_product(envelope.dt_bits(), envelope.period_ns())?;
    if clock.period_ns.is_some_and(|period| period > MAX_EXACT_PERIOD_NS) || step_duration_ns > MAX_EXACT_PERIOD_NS
    {
        return Err(TimebaseError::InexactPeriod);
    }
    if clock.period_ns.is_none() || clock.origin_ns.is_none() {
        return Err(TimebaseError::MissingEpoch);
    }
    if clock.epoch != envelope.epoch() {
        return Err(TimebaseError::StaleEpoch { event: envelope.epoch(), clock: clock.epoch });
    }
    if clock.origin_ns != Some(envelope.origin_ns()) || clock.period_ns != Some(envelope.period_ns()) {
        return Err(TimebaseError::AmbiguousEpoch);
    }
    if clock.dt_bits != envelope.dt_bits() {
        return Err(TimebaseError::Mismatch { left: clock.dt_bits, right: envelope.dt_bits() });
    }
    if step_duration_ns != envelope.period_ns() || t0_ns < envelope.origin_ns() {
        return Err(TimebaseError::OffGrid);
    }
    let delta = t0_ns - envelope.origin_ns();
    if !delta.is_multiple_of(envelope.period_ns()) {
        return Err(TimebaseError::OffGrid);
    }
    let start = delta / envelope.period_ns();
    let _ = clock.tick;
    for k in 0..n_action_steps {
        let from_v2 = t0_ns
            .checked_add((k as u64).checked_mul(step_duration_ns).ok_or(TimebaseError::ScheduleOverflow {
                tick: k as u64,
                period_ns: step_duration_ns,
            })?)
            .ok_or(TimebaseError::ScheduleOverflow { tick: k as u64, period_ns: step_duration_ns })?;
        let from_grid = tick_stamp_ns(
            envelope.origin_ns(),
            envelope.period_ns(),
            start.checked_add(k as u64).ok_or(TimebaseError::ScheduleOverflow {
                tick: start,
                period_ns: envelope.period_ns(),
            })?,
        )?;
        if from_v2 != from_grid {
            return Err(TimebaseError::OffGrid);
        }
    }
    Ok(())
}

/// SHA-256 of a Ferric codec v2 body. A matching digest does not authorize a rollout.
#[must_use]
pub fn ferric_v2_digest(bytes: &[u8]) -> [u8; 32] {
    crate::reservoir::sha256(bytes)
}

/// Read the action-step count from a Ferric codec v2 body. Rollout stays refused.
///
/// # Errors
///
/// [`TimebaseError::BadDt`] when the magic, version, or a length is not the v2 layout.
pub fn parse_ferric_v2_steps(bytes: &[u8]) -> Result<u32, TimebaseError> {
    const MAGIC: &[u8] = b"FERRIC-SMOLVLA-CHUNK\0";
    if bytes.len() < MAGIC.len() + 4 || &bytes[..MAGIC.len()] != MAGIC {
        return Err(TimebaseError::BadDt);
    }
    let mut at = MAGIC.len();
    let version = read_u32(bytes, &mut at)?;
    if version != 2 {
        return Err(TimebaseError::BadDt);
    }
    skip_str(bytes, &mut at)?;
    skip_str(bytes, &mut at)?;
    skip_exact(bytes, &mut at, 64)?;
    skip_exact(bytes, &mut at, 64)?;
    skip_exact(bytes, &mut at, 64)?;
    skip_str(bytes, &mut at)?;
    skip_exact(bytes, &mut at, 8)?;
    skip_exact(bytes, &mut at, 8)?;
    read_u32(bytes, &mut at)
}

fn read_u32(bytes: &[u8], at: &mut usize) -> Result<u32, TimebaseError> {
    if *at + 4 > bytes.len() {
        return Err(TimebaseError::BadDt);
    }
    let mut buf = [0u8; 4];
    buf.copy_from_slice(&bytes[*at..*at + 4]);
    let value = u32::from_le_bytes(buf);
    *at += 4;
    Ok(value)
}

fn skip_exact(bytes: &[u8], at: &mut usize, n: usize) -> Result<(), TimebaseError> {
    if *at + n > bytes.len() {
        return Err(TimebaseError::BadDt);
    }
    *at += n;
    Ok(())
}

fn skip_str(bytes: &[u8], at: &mut usize) -> Result<(), TimebaseError> {
    let n = read_u32(bytes, at)? as usize;
    skip_exact(bytes, at, n)
}

/// One closed-loop step, as ferromorphic can already record it.
///
/// `epoch` is [`Sim::epoch`]. `step` is the tick index passed to the spikes of that call, which
/// is [`Sim::t`] before [`Sim::step`] increments it. `dt_bits` is `dt.to_bits()`. Spikes are in
/// `(t, source)` order.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct StepReceipt {
    /// Episode identity.
    pub epoch: u64,
    /// Tick index of this step.
    pub step: u64,
    /// `dt.to_bits()`.
    pub dt_bits: u64,
    /// `clocked` or `event`.
    pub mode: &'static str,
    /// Spikes emitted on this step, `(t, source)` with `t == step`.
    pub spikes: Vec<(u64, u32)>,
}

impl StepReceipt {
    /// Record the spikes [`Sim::run`] would have stored for one step.
    ///
    /// The caller passes `sim.t` from before `step`, and the vector `step` returned.
    #[must_use]
    pub fn from_step(epoch: u64, step: u64, dt: f64, mode: Mode, fired: &[u32]) -> Self {
        let mode = match mode {
            Mode::Clocked => "clocked",
            Mode::EventDriven => "event",
        };
        Self {
            epoch,
            step,
            dt_bits: dt.to_bits(),
            mode,
            spikes: fired.iter().map(|&source| (step, source)).collect(),
        }
    }

    /// Line-oriented text. The first line is `ferromorphic-step 2`.
    #[must_use]
    pub fn to_text(&self) -> String {
        let mut out = format!(
            "ferromorphic-step 2\nepoch {}\nstep {}\ndt_bits {:016x}\nmode {}\n",
            self.epoch, self.step, self.dt_bits, self.mode
        );
        for (t, source) in &self.spikes {
            out.push_str(&format!("spike {t} {source}\n"));
        }
        out
    }

    /// Parse [`StepReceipt::to_text`].
    ///
    /// # Errors
    ///
    /// [`TimebaseError::BadDt`] for a malformed record. The name is the refusal; the text has no
    /// separate error type.
    pub fn from_text(text: &str) -> Result<Self, TimebaseError> {
        let mut lines = text.lines();
        if lines.next() != Some("ferromorphic-step 2") {
            return Err(TimebaseError::BadDt);
        }
        let epoch = parse_key(lines.next(), "epoch")?;
        let step = parse_key(lines.next(), "step")?;
        let bits_line = lines.next().unwrap_or("");
        let bits_hex = bits_line.strip_prefix("dt_bits ").ok_or(TimebaseError::BadDt)?;
        let dt_bits = u64::from_str_radix(bits_hex, 16).map_err(|_| TimebaseError::BadDt)?;
        let mode_line = lines.next().unwrap_or("");
        let mode = match mode_line.strip_prefix("mode ") {
            Some("clocked") => "clocked",
            Some("event") => "event",
            _ => return Err(TimebaseError::BadDt),
        };
        let mut spikes = Vec::new();
        for line in lines {
            if line.is_empty() {
                continue;
            }
            let rest = line.strip_prefix("spike ").ok_or(TimebaseError::BadDt)?;
            let (t, source) = rest.split_once(' ').ok_or(TimebaseError::BadDt)?;
            let t: u64 = t.parse().map_err(|_| TimebaseError::BadDt)?;
            let source: u32 = source.parse().map_err(|_| TimebaseError::BadDt)?;
            if t != step {
                return Err(TimebaseError::Unordered);
            }
            if let Some((prev_t, prev_s)) = spikes.last().copied()
                && (t, source) < (prev_t, prev_s)
            {
                return Err(TimebaseError::Unordered);
            }
            spikes.push((t, source));
        }
        Ok(Self { epoch, step, dt_bits, mode, spikes })
    }
}

fn parse_key(line: Option<&str>, key: &str) -> Result<u64, TimebaseError> {
    let line = line.ok_or(TimebaseError::BadDt)?;
    let rest = line.strip_prefix(key).and_then(|s| s.strip_prefix(' ')).ok_or(TimebaseError::BadDt)?;
    rest.parse().map_err(|_| TimebaseError::BadDt)
}

// Episode envelope v2 and the chunk binding.
//
// Envelope v1 above is kept byte for byte. Everything below is additive and shares no parser with
// it. The rules are the ones agreed by the ferromorphic, ferric and ferromotion owners for the
// SO-100 30 Hz path: reduced integer rationals for every duration, one exact round-to-nearest-even
// for the `f64` step, and a separate per-chunk record that binds to the envelope by hash.

/// Header line of envelope v1 text, without its newline. [`EpisodeEnvelope::to_text`] writes it.
pub const EPISODE_ENVELOPE_V1_HEADER: &str = "ferromorphic-episode 1";
/// Header line of envelope v2 text, without its newline.
pub const EPISODE_ENVELOPE_V2_HEADER: &str = "ferromorphic-episode 2";
/// The `version` value an envelope v2 record must carry.
pub const EPISODE_ENVELOPE_V2_VERSION: u32 = 2;
/// Header line of a chunk binding record, without its newline. Version 1 is the only one.
pub const CHUNK_BINDING_HEADER: &str = "ferromorphic-chunk-binding 1";
/// Largest `n_action_steps` [`verify_chunk_binding`] accepts. Ferric's `chunk_size` is 50.
pub const MAX_ACTION_STEPS: u32 = 50;

const NS_PER_S: u128 = 1_000_000_000;
const EPISODE_PREFIX: &str = "ferromorphic-episode ";
const BINDING_PREFIX: &str = "ferromorphic-chunk-binding ";
const ENVELOPE_V2_KEYS: [&str; 9] = [
    "version",
    "epoch",
    "dt_num_ns",
    "dt_den",
    "dt_bits",
    "period_num_ns",
    "period_den",
    "origin_ns",
    "episode_nonce",
];
const CHUNK_BINDING_KEYS: [&str; 9] = [
    "envelope_sha256",
    "epoch",
    "chunk_index",
    "t0_num_ns",
    "t0_den",
    "period_num_ns",
    "period_den",
    "n_action_steps",
    "chunk_sha256",
];

/// Why an envelope v2 record, a chunk binding record, or a binding check was refused.
///
/// Text variants come first, then value variants, then one variant per binding check. No variant
/// is a rounding fallback: every refusal leaves the caller's state untouched.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum EpisodeError {
    /// The first line names this record kind at a version this crate does not parse.
    UnknownVersion,
    /// The first line is not a header of this record kind at all.
    UnknownHeader,
    /// The `version` line disagrees with the version named by the header.
    VersionMismatch,
    /// The text is not terminated by exactly one `\n`.
    MissingNewline,
    /// Bytes follow the last canonical line.
    TrailingBytes,
    /// A line is not `key value`, or its key is not one of the record's keys.
    UnknownLine,
    /// A canonical line is absent.
    MissingLine,
    /// A canonical line appears twice.
    DuplicateLine,
    /// Every canonical line is present, but not in header order.
    ReorderedLine,
    /// A decimal value is empty, signed, has a non-canonical leading zero, or a non-digit byte.
    BadDecimal,
    /// A hex value has the wrong length or a byte outside `0-9a-f`. Uppercase is refused.
    BadHex,
    /// A value or an intermediate product does not fit its integer type. Nothing wraps.
    Overflow,
    /// A rational has denominator zero.
    ZeroDenominator,
    /// A duration (`dt` or a period) has numerator zero.
    ZeroDuration,
    /// A rational is not in lowest terms, so equal times would not have equal bytes.
    NotReduced {
        /// Numerator as given, nanoseconds.
        num_ns: u64,
        /// Denominator as given.
        den: u64,
    },
    /// The `dt_bits` line is not the round-to-nearest-even `f64` of `dt_num_ns / dt_den` ns.
    DtBitsMismatch {
        /// Bits computed by [`rne_f64_seconds`].
        expected: u64,
        /// Bits the record carried.
        got: u64,
    },
    /// `period / dt` is not a positive integer.
    PeriodNotMultipleOfDt,
    /// The binding's `envelope_sha256` is not the SHA-256 of the envelope's canonical text.
    EnvelopeHashMismatch,
    /// The binding's epoch is not the envelope's.
    EpochMismatch {
        /// Epoch on the binding.
        binding: u64,
        /// Epoch on the envelope.
        envelope: u64,
    },
    /// The binding's period is not the envelope's period.
    PeriodNotEnvelope,
    /// The binding's period is not the period decoded from the chunk.
    PeriodNotChunk,
    /// The binding's `t0` is not the `t0` decoded from the chunk.
    T0NotChunk,
    /// The binding's `n_action_steps` is not the count decoded from the chunk.
    StepsNotChunk {
        /// Count on the binding.
        binding: u32,
        /// Count decoded from the chunk.
        chunk: u32,
    },
    /// `n_action_steps` is zero. A binding that executes nothing is not accepted.
    NoActionSteps,
    /// `n_action_steps` is above [`MAX_ACTION_STEPS`].
    TooManyActionSteps {
        /// Count on the binding.
        n: u32,
    },
    /// `t0` is at or after the origin and is not `origin_ns + k * period` for an integer `k`.
    OffGrid,
    /// `t0` is before the envelope's `origin_ns`, so no `k >= 0` exists.
    BeforeOrigin,
    /// `chunk_index` is not strictly greater than the previous accepted one.
    ChunkIndexNotIncreasing {
        /// Previous accepted index.
        previous: u64,
        /// Index on this binding.
        got: u64,
    },
    /// `t0` is earlier than the previous accepted `t0`.
    Late,
    /// `t0` equals the previous accepted `t0`. A later `chunk_index` needs a strictly larger `k`.
    RepeatedT0,
    /// The previous accepted state names a different envelope hash or epoch.
    ForeignPrevious,
}

impl core::fmt::Display for EpisodeError {
    fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        match self {
            Self::UnknownVersion => f.write_str("the header names a version this crate does not parse"),
            Self::UnknownHeader => f.write_str("the first line is not a header of this record kind"),
            Self::VersionMismatch => f.write_str("the version line disagrees with the header"),
            Self::MissingNewline => f.write_str("the record does not end with a newline"),
            Self::TrailingBytes => f.write_str("bytes follow the last canonical line"),
            Self::UnknownLine => f.write_str("a line is not one of the record's keys"),
            Self::MissingLine => f.write_str("a canonical line is missing"),
            Self::DuplicateLine => f.write_str("a canonical line is repeated"),
            Self::ReorderedLine => f.write_str("the canonical lines are out of order"),
            Self::BadDecimal => f.write_str("a decimal value is not canonical"),
            Self::BadHex => f.write_str("a hex value is not canonical lowercase hex"),
            Self::Overflow => f.write_str("an integer value or product overflows"),
            Self::ZeroDenominator => f.write_str("a rational has denominator zero"),
            Self::ZeroDuration => f.write_str("a duration has numerator zero"),
            Self::NotReduced { num_ns, den } => write!(f, "{num_ns}/{den} is not in lowest terms"),
            Self::DtBitsMismatch { expected, got } => {
                write!(f, "dt_bits {got:016x} are not the nearest-even f64 {expected:016x}")
            }
            Self::PeriodNotMultipleOfDt => f.write_str("period / dt is not a positive integer"),
            Self::EnvelopeHashMismatch => f.write_str("envelope_sha256 is not the envelope's hash"),
            Self::EpochMismatch { binding, envelope } => {
                write!(f, "binding epoch {binding} is not envelope epoch {envelope}")
            }
            Self::PeriodNotEnvelope => f.write_str("the binding period is not the envelope period"),
            Self::PeriodNotChunk => f.write_str("the binding period is not the chunk period"),
            Self::T0NotChunk => f.write_str("the binding t0 is not the chunk t0"),
            Self::StepsNotChunk { binding, chunk } => {
                write!(f, "binding n_action_steps {binding} is not chunk n {chunk}")
            }
            Self::NoActionSteps => f.write_str("n_action_steps is zero"),
            Self::TooManyActionSteps { n } => write!(f, "n_action_steps {n} is above {MAX_ACTION_STEPS}"),
            Self::OffGrid => f.write_str("t0 is not origin plus a whole number of periods"),
            Self::BeforeOrigin => f.write_str("t0 is before the episode origin"),
            Self::ChunkIndexNotIncreasing { previous, got } => {
                write!(f, "chunk_index {got} is not above the previous {previous}")
            }
            Self::Late => f.write_str("t0 is earlier than the previous accepted t0"),
            Self::RepeatedT0 => f.write_str("t0 equals the previous accepted t0"),
            Self::ForeignPrevious => f.write_str("the previous state belongs to another episode"),
        }
    }
}

impl std::error::Error for EpisodeError {}

/// A time in nanoseconds as a reduced fraction `num_ns / den`.
///
/// The invariant is `den > 0` and `gcd(num_ns, den) == 1`, so two equal times always have equal
/// fields, equal text, and equal hashes. Zero is only `0/1`. Durations additionally need
/// `num_ns > 0`, which the envelope and the binding check. Arithmetic on these values is done in
/// checked `u128`, never in `f64`.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct NsRational {
    num_ns: u64,
    den: u64,
}

impl NsRational {
    /// Accept `num_ns / den` only when it is already in lowest terms.
    ///
    /// # Errors
    ///
    /// [`EpisodeError::ZeroDenominator`] when `den == 0`. [`EpisodeError::NotReduced`] when
    /// `gcd(num_ns, den) != 1`, which includes `0/den` for any `den > 1`.
    pub fn try_new(num_ns: u64, den: u64) -> Result<Self, EpisodeError> {
        if den == 0 {
            return Err(EpisodeError::ZeroDenominator);
        }
        if gcd(num_ns, den) != 1 {
            return Err(EpisodeError::NotReduced { num_ns, den });
        }
        Ok(Self { num_ns, den })
    }

    /// A whole number of nanoseconds, `ns / 1`. Always reduced.
    #[must_use]
    pub fn from_ns(ns: u64) -> Self {
        Self { num_ns: ns, den: 1 }
    }

    /// Numerator, nanoseconds.
    #[must_use]
    pub fn num_ns(self) -> u64 {
        self.num_ns
    }

    /// Denominator, at least 1.
    #[must_use]
    pub fn den(self) -> u64 {
        self.den
    }
}

fn gcd(mut a: u64, mut b: u64) -> u64 {
    while b != 0 {
        let r = a % b;
        a = b;
        b = r;
    }
    a
}

fn mul_u128(a: u128, b: u128) -> Result<u128, EpisodeError> {
    a.checked_mul(b).ok_or(EpisodeError::Overflow)
}

/// `left < right` for two rationals, by cross-multiplication in checked `u128`.
fn rational_lt(left: NsRational, right: NsRational) -> Result<bool, EpisodeError> {
    let l = mul_u128(u128::from(left.num_ns), u128::from(right.den))?;
    let r = mul_u128(u128::from(right.num_ns), u128::from(left.den))?;
    Ok(l < r)
}

/// The `f64` bit pattern of `num_ns / (den * 10^9)` seconds, rounded ONCE to nearest, ties to even.
///
/// The quotient is computed by exact binary long division in `u128`: the integer part, then one
/// fraction bit per doubling of the remainder, until 53 significant bits and a round bit are known.
/// Every bit after that, and any non-zero remainder, is the sticky bit. Nothing passes through an
/// `f64` division, so there is no second rounding. For `1/600` s (`5000000/3` ns) the result is
/// the bits of `1.0 / 600.0`, `0x3f5b4e81b4e81b4f`.
///
/// Every input in the domain is a normal `f64`: the value lies between `2^-94` and `2^35`.
/// This is the routine for an envelope's `dt_bits` and for a plant timestep stated as a rational.
///
/// # Errors
///
/// [`EpisodeError::ZeroDenominator`] when `den == 0`. [`EpisodeError::ZeroDuration`] when
/// `num_ns == 0`. [`EpisodeError::Overflow`] only if a checked product failed, which the bounds
/// above rule out.
pub fn rne_f64_seconds(num_ns: u64, den: u64) -> Result<u64, EpisodeError> {
    if den == 0 {
        return Err(EpisodeError::ZeroDenominator);
    }
    if num_ns == 0 {
        return Err(EpisodeError::ZeroDuration);
    }
    let d = mul_u128(u128::from(den), NS_PER_S)?;
    rne_f64_ratio(u128::from(num_ns), d)
}

/// Round-to-nearest-even `f64` bits of `n / d` for `n > 0` and `0 < d <= 2^127`.
///
/// Any such quotient lies in `[2^-127, 2^128)`, inside the normal `f64` range, so no subnormal or
/// infinite case exists here.
fn rne_f64_ratio(n: u128, d: u128) -> Result<u64, EpisodeError> {
    if n == 0 || d == 0 || d > 1u128 << 127 {
        return Err(EpisodeError::Overflow);
    }
    let int = n / d;
    let mut rem = n % d;
    let mut sig = Significand::default();
    let mut exp: i32;
    if int > 0 {
        let len = 128 - int.leading_zeros();
        exp = i32::try_from(len).map_err(|_| EpisodeError::Overflow)? - 1;
        for i in (0..len).rev() {
            sig.push((int >> i) & 1 == 1);
        }
    } else {
        exp = 0;
        loop {
            exp -= 1;
            rem = mul_u128(rem, 2)?;
            if rem >= d {
                rem -= d;
                sig.push(true);
                break;
            }
        }
    }
    while sig.guard.is_none() {
        rem = mul_u128(rem, 2)?;
        let bit = rem >= d;
        if bit {
            rem -= d;
        }
        sig.push(bit);
    }
    let sticky = sig.sticky || rem != 0;
    let mut mant = sig.mant;
    if sig.guard == Some(true) && (sticky || mant & 1 == 1) {
        mant += 1;
        if mant == 1u64 << 53 {
            mant >>= 1;
            exp += 1;
        }
    }
    let biased = u64::try_from(exp + 1023).map_err(|_| EpisodeError::Overflow)?;
    Ok((biased << 52) | (mant & ((1u64 << 52) - 1)))
}

/// The leading 53 bits of a binary expansion, then the round bit, then the OR of the rest.
#[derive(Default)]
struct Significand {
    mant: u64,
    taken: u32,
    guard: Option<bool>,
    sticky: bool,
}

impl Significand {
    fn push(&mut self, bit: bool) {
        if self.taken < 53 {
            self.mant = (self.mant << 1) | u64::from(bit);
            self.taken += 1;
        } else if self.guard.is_none() {
            self.guard = Some(bit);
        } else {
            self.sticky |= bit;
        }
    }
}

/// `period / dt` as a whole number of neural steps, computed exactly.
///
/// The ratio is `period_num_ns * dt_den / (period_den * dt_num_ns)` in checked `u128`. It must
/// divide with no remainder and be at least 1. `100000000/3` over `5000000/3` is 20.
///
/// # Errors
///
/// [`EpisodeError::ZeroDuration`] when either numerator is zero.
/// [`EpisodeError::PeriodNotMultipleOfDt`] when the division leaves a remainder, which includes a
/// period shorter than `dt`. [`EpisodeError::Overflow`] when the quotient does not fit in `u64`.
pub fn steps_per_action(period: NsRational, dt: NsRational) -> Result<u64, EpisodeError> {
    if period.num_ns == 0 || dt.num_ns == 0 {
        return Err(EpisodeError::ZeroDuration);
    }
    let num = mul_u128(u128::from(period.num_ns), u128::from(dt.den))?;
    let den = mul_u128(u128::from(period.den), u128::from(dt.num_ns))?;
    if num % den != 0 {
        return Err(EpisodeError::PeriodNotMultipleOfDt);
    }
    u64::try_from(num / den).map_err(|_| EpisodeError::Overflow)
}

/// Envelope v2: one episode's clock with `dt` and the period as exact rationals.
///
/// Fields are private and the constructor derives `dt_bits` with [`rne_f64_seconds`] and
/// `steps_per_action` with [`steps_per_action`], so a value of this type always satisfies both
/// rules. `episode_nonce` is an input: this crate never reads OS randomness or a clock to make one,
/// so the same inputs give the same text, and a fresh nonce from the harness gives a fresh hash.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct EpisodeEnvelopeV2 {
    epoch: u64,
    dt: NsRational,
    dt_bits: u64,
    period: NsRational,
    origin_ns: u64,
    episode_nonce: [u8; 32],
    steps_per_action: u64,
}

impl EpisodeEnvelopeV2 {
    /// Build a version-2 envelope.
    ///
    /// # Errors
    ///
    /// [`EpisodeError::ZeroDuration`] when `dt` or `period` is zero.
    /// [`EpisodeError::PeriodNotMultipleOfDt`] or [`EpisodeError::Overflow`] from
    /// [`steps_per_action`].
    pub fn try_new(
        epoch: u64,
        dt: NsRational,
        period: NsRational,
        origin_ns: u64,
        episode_nonce: [u8; 32],
    ) -> Result<Self, EpisodeError> {
        let dt_bits = rne_f64_seconds(dt.num_ns, dt.den)?;
        let steps_per_action = steps_per_action(period, dt)?;
        Ok(Self { epoch, dt, dt_bits, period, origin_ns, episode_nonce, steps_per_action })
    }

    /// Envelope version, always [`EPISODE_ENVELOPE_V2_VERSION`].
    #[must_use]
    pub fn version(&self) -> u32 {
        EPISODE_ENVELOPE_V2_VERSION
    }
    /// Episode identity.
    #[must_use]
    pub fn epoch(&self) -> u64 {
        self.epoch
    }
    /// Neural step, nanoseconds as a reduced rational.
    #[must_use]
    pub fn dt(&self) -> NsRational {
        self.dt
    }
    /// Bits of the one nearest-even `f64` of `dt` in seconds.
    #[must_use]
    pub fn dt_bits(&self) -> u64 {
        self.dt_bits
    }
    /// `f64::from_bits(dt_bits)`, the value a [`Sim`] must be built with.
    #[must_use]
    pub fn dt_seconds(&self) -> f64 {
        f64::from_bits(self.dt_bits)
    }
    /// Action period, nanoseconds as a reduced rational.
    #[must_use]
    pub fn period(&self) -> NsRational {
        self.period
    }
    /// Nanosecond stamp of step 0. An integer.
    #[must_use]
    pub fn origin_ns(&self) -> u64 {
        self.origin_ns
    }
    /// The 32-byte episode nonce supplied by the caller.
    #[must_use]
    pub fn episode_nonce(&self) -> [u8; 32] {
        self.episode_nonce
    }
    /// Neural steps per action period, the exact integer `period / dt`.
    #[must_use]
    pub fn steps_per_action(&self) -> u64 {
        self.steps_per_action
    }

    /// Canonical text: the header `ferromorphic-episode 2`, then one `key value` line each for
    /// `version`, `epoch`, `dt_num_ns`, `dt_den`, `dt_bits` (16 lowercase hex digits),
    /// `period_num_ns`, `period_den`, `origin_ns` and `episode_nonce` (64 lowercase hex digits),
    /// in that order, every line ending in `\n`.
    #[must_use]
    pub fn to_text(&self) -> String {
        format!(
            "{EPISODE_ENVELOPE_V2_HEADER}\nversion {}\nepoch {}\ndt_num_ns {}\ndt_den {}\ndt_bits {:016x}\nperiod_num_ns {}\nperiod_den {}\norigin_ns {}\nepisode_nonce {}\n",
            EPISODE_ENVELOPE_V2_VERSION,
            self.epoch,
            self.dt.num_ns,
            self.dt.den,
            self.dt_bits,
            self.period.num_ns,
            self.period.den,
            self.origin_ns,
            hex_lower(&self.episode_nonce)
        )
    }

    /// SHA-256 of [`EpisodeEnvelopeV2::to_text`], the value a chunk binding carries.
    #[must_use]
    pub fn sha256(&self) -> [u8; 32] {
        crate::reservoir::sha256(self.to_text().as_bytes())
    }

    /// Parse the canonical text and rebuild it through [`EpisodeEnvelopeV2::try_new`].
    ///
    /// The parser is strict. A record it accepts re-emits the same bytes from `to_text`.
    ///
    /// # Errors
    ///
    /// Text: [`EpisodeError::UnknownVersion`], [`EpisodeError::UnknownHeader`],
    /// [`EpisodeError::MissingNewline`], [`EpisodeError::TrailingBytes`],
    /// [`EpisodeError::UnknownLine`], [`EpisodeError::MissingLine`],
    /// [`EpisodeError::DuplicateLine`], [`EpisodeError::ReorderedLine`].
    /// Values: [`EpisodeError::VersionMismatch`], [`EpisodeError::BadDecimal`],
    /// [`EpisodeError::BadHex`], [`EpisodeError::Overflow`], [`EpisodeError::ZeroDenominator`],
    /// [`EpisodeError::NotReduced`], [`EpisodeError::DtBitsMismatch`], and the variants of
    /// [`EpisodeEnvelopeV2::try_new`].
    pub fn from_text(text: &str) -> Result<Self, EpisodeError> {
        let v = parse_record(text, EPISODE_ENVELOPE_V2_HEADER, EPISODE_PREFIX, &ENVELOPE_V2_KEYS)?;
        let version = u32::try_from(parse_decimal(v[0])?).map_err(|_| EpisodeError::Overflow)?;
        if version != EPISODE_ENVELOPE_V2_VERSION {
            return Err(EpisodeError::VersionMismatch);
        }
        let epoch = parse_decimal(v[1])?;
        let dt = NsRational::try_new(parse_decimal(v[2])?, parse_decimal(v[3])?)?;
        let dt_bits = parse_hex_u64(v[4])?;
        let period = NsRational::try_new(parse_decimal(v[5])?, parse_decimal(v[6])?)?;
        let origin_ns = parse_decimal(v[7])?;
        let episode_nonce = parse_hex_32(v[8])?;
        let envelope = Self::try_new(epoch, dt, period, origin_ns, episode_nonce)?;
        if envelope.dt_bits != dt_bits {
            return Err(EpisodeError::DtBitsMismatch { expected: envelope.dt_bits, got: dt_bits });
        }
        Ok(envelope)
    }
}

/// Either envelope version, chosen by the header line.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum EpisodeRecord {
    /// `ferromorphic-episode 1`, parsed by [`EpisodeEnvelope::from_text`] unchanged.
    V1(EpisodeEnvelope),
    /// `ferromorphic-episode 2`, parsed by [`EpisodeEnvelopeV2::from_text`].
    V2(EpisodeEnvelopeV2),
}

/// Why [`EpisodeRecord::from_text`] refused a record.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum EpisodeRecordError {
    /// The first line, up to the first `\n`, is neither envelope header.
    UnknownHeader,
    /// The v1 parser refused the record.
    V1(TimebaseError),
    /// The v2 parser refused the record.
    V2(EpisodeError),
}

impl core::fmt::Display for EpisodeRecordError {
    fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        match self {
            Self::UnknownHeader => f.write_str("the first line is not an episode envelope header"),
            Self::V1(e) => write!(f, "envelope v1: {e}"),
            Self::V2(e) => write!(f, "envelope v2: {e}"),
        }
    }
}

impl std::error::Error for EpisodeRecordError {}

impl EpisodeRecord {
    /// Route by the exact first line: `ferromorphic-episode 1` to the v1 parser and
    /// `ferromorphic-episode 2` to the v2 parser. No other first line is parsed.
    ///
    /// # Errors
    ///
    /// [`EpisodeRecordError::UnknownHeader`] for any other first line, otherwise the parser's own
    /// error wrapped in [`EpisodeRecordError::V1`] or [`EpisodeRecordError::V2`].
    pub fn from_text(text: &str) -> Result<Self, EpisodeRecordError> {
        let header = text.split('\n').next().unwrap_or("");
        if header == EPISODE_ENVELOPE_V1_HEADER {
            EpisodeEnvelope::from_text(text).map(Self::V1).map_err(EpisodeRecordError::V1)
        } else if header == EPISODE_ENVELOPE_V2_HEADER {
            EpisodeEnvelopeV2::from_text(text).map(Self::V2).map_err(EpisodeRecordError::V2)
        } else {
            Err(EpisodeRecordError::UnknownHeader)
        }
    }

    /// The canonical text of whichever version this is.
    #[must_use]
    pub fn to_text(&self) -> String {
        match self {
            Self::V1(e) => e.to_text(),
            Self::V2(e) => e.to_text(),
        }
    }
}

/// `ferromorphic-chunk-binding 1`: one action chunk bound to one envelope v2 by hash.
///
/// The chain runs one way. The binding names the envelope's SHA-256, the envelope names no chunk.
/// `chunk_sha256` is Ferric's `digest_sha256`, SHA-256 over the full canonical chunk bytes as
/// emitted, header included. This crate does not link Ferric and does not decode a chunk here.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct ChunkBinding {
    envelope_sha256: [u8; 32],
    epoch: u64,
    chunk_index: u64,
    t0: NsRational,
    period: NsRational,
    n_action_steps: u32,
    chunk_sha256: [u8; 32],
}

impl ChunkBinding {
    /// Build a binding record. Only the record's own shape is checked here, so
    /// [`verify_chunk_binding`] is where every agreement rule is refused.
    ///
    /// # Errors
    ///
    /// [`EpisodeError::ZeroDuration`] when the period is zero.
    pub fn try_new(
        envelope_sha256: [u8; 32],
        epoch: u64,
        chunk_index: u64,
        t0: NsRational,
        period: NsRational,
        n_action_steps: u32,
        chunk_sha256: [u8; 32],
    ) -> Result<Self, EpisodeError> {
        if period.num_ns == 0 {
            return Err(EpisodeError::ZeroDuration);
        }
        Ok(Self { envelope_sha256, epoch, chunk_index, t0, period, n_action_steps, chunk_sha256 })
    }

    /// Build a binding whose hash, epoch and period are copied from `envelope`.
    #[must_use]
    pub fn for_envelope(
        envelope: &EpisodeEnvelopeV2,
        chunk_index: u64,
        t0: NsRational,
        n_action_steps: u32,
        chunk_sha256: [u8; 32],
    ) -> Self {
        Self {
            envelope_sha256: envelope.sha256(),
            epoch: envelope.epoch,
            chunk_index,
            t0,
            period: envelope.period,
            n_action_steps,
            chunk_sha256,
        }
    }

    /// SHA-256 of the bound envelope's canonical text.
    #[must_use]
    pub fn envelope_sha256(&self) -> [u8; 32] {
        self.envelope_sha256
    }
    /// Episode identity the binding claims.
    #[must_use]
    pub fn epoch(&self) -> u64 {
        self.epoch
    }
    /// Position of this chunk in the episode. Strictly increasing across accepted bindings.
    #[must_use]
    pub fn chunk_index(&self) -> u64 {
        self.chunk_index
    }
    /// Stamp of the chunk's first action, nanoseconds as a reduced rational.
    #[must_use]
    pub fn t0(&self) -> NsRational {
        self.t0
    }
    /// Action period the binding claims, nanoseconds as a reduced rational.
    #[must_use]
    pub fn period(&self) -> NsRational {
        self.period
    }
    /// Action steps the chunk carries.
    #[must_use]
    pub fn n_action_steps(&self) -> u32 {
        self.n_action_steps
    }
    /// Ferric `digest_sha256` of the chunk bytes.
    #[must_use]
    pub fn chunk_sha256(&self) -> [u8; 32] {
        self.chunk_sha256
    }

    /// Canonical text: the header `ferromorphic-chunk-binding 1`, then `envelope_sha256`,
    /// `epoch`, `chunk_index`, `t0_num_ns`, `t0_den`, `period_num_ns`, `period_den`,
    /// `n_action_steps` and `chunk_sha256`, one `key value` line each, every line ending in `\n`.
    /// Both hashes are 64 lowercase hex digits.
    #[must_use]
    pub fn to_text(&self) -> String {
        format!(
            "{CHUNK_BINDING_HEADER}\nenvelope_sha256 {}\nepoch {}\nchunk_index {}\nt0_num_ns {}\nt0_den {}\nperiod_num_ns {}\nperiod_den {}\nn_action_steps {}\nchunk_sha256 {}\n",
            hex_lower(&self.envelope_sha256),
            self.epoch,
            self.chunk_index,
            self.t0.num_ns,
            self.t0.den,
            self.period.num_ns,
            self.period.den,
            self.n_action_steps,
            hex_lower(&self.chunk_sha256)
        )
    }

    /// SHA-256 of [`ChunkBinding::to_text`], the value a step receipt can carry.
    #[must_use]
    pub fn sha256(&self) -> [u8; 32] {
        crate::reservoir::sha256(self.to_text().as_bytes())
    }

    /// Parse the canonical text with the same strict rules as [`EpisodeEnvelopeV2::from_text`].
    ///
    /// # Errors
    ///
    /// The text and value variants listed on [`EpisodeEnvelopeV2::from_text`], except
    /// [`EpisodeError::VersionMismatch`] and [`EpisodeError::DtBitsMismatch`], which this record
    /// has no field for. [`EpisodeError::Overflow`] when `n_action_steps` exceeds `u32`.
    /// [`EpisodeError::ZeroDuration`] when the period is zero.
    pub fn from_text(text: &str) -> Result<Self, EpisodeError> {
        let v = parse_record(text, CHUNK_BINDING_HEADER, BINDING_PREFIX, &CHUNK_BINDING_KEYS)?;
        let envelope_sha256 = parse_hex_32(v[0])?;
        let epoch = parse_decimal(v[1])?;
        let chunk_index = parse_decimal(v[2])?;
        let t0 = NsRational::try_new(parse_decimal(v[3])?, parse_decimal(v[4])?)?;
        let period = NsRational::try_new(parse_decimal(v[5])?, parse_decimal(v[6])?)?;
        let n_action_steps = u32::try_from(parse_decimal(v[7])?).map_err(|_| EpisodeError::Overflow)?;
        let chunk_sha256 = parse_hex_32(v[8])?;
        Self::try_new(envelope_sha256, epoch, chunk_index, t0, period, n_action_steps, chunk_sha256)
    }
}

/// What the receiver decoded from the chunk bytes themselves, for [`verify_chunk_binding`].
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct ChunkFacts {
    /// The chunk's own `t0`, nanoseconds.
    pub t0: NsRational,
    /// The chunk's own step period, nanoseconds.
    pub period: NsRational,
    /// The chunk's own `n`.
    pub n_action_steps: u32,
}

/// The last accepted binding of an episode. Only [`verify_chunk_binding`] makes one.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct BindingState {
    envelope_sha256: [u8; 32],
    epoch: u64,
    chunk_index: u64,
    t0: NsRational,
}

impl BindingState {
    /// Envelope hash of the accepted binding.
    #[must_use]
    pub fn envelope_sha256(&self) -> [u8; 32] {
        self.envelope_sha256
    }
    /// Epoch of the accepted binding.
    #[must_use]
    pub fn epoch(&self) -> u64 {
        self.epoch
    }
    /// Index of the accepted binding.
    #[must_use]
    pub fn chunk_index(&self) -> u64 {
        self.chunk_index
    }
    /// `t0` of the accepted binding.
    #[must_use]
    pub fn t0(&self) -> NsRational {
        self.t0
    }
}

/// Check one chunk binding against its envelope, the decoded chunk, and the previous acceptance.
///
/// This is a pure function. Nothing is rounded: rationals are compared field by field, which is
/// exact because both sides are reduced, and the grid test is a cross-multiplication in checked
/// `u128`. On success it returns the state to pass as `previous` for the next chunk. The checks
/// run in the order the error variants are listed below, and the first failure is returned.
///
/// # Errors
///
/// [`EpisodeError::EnvelopeHashMismatch`], [`EpisodeError::EpochMismatch`],
/// [`EpisodeError::PeriodNotEnvelope`], [`EpisodeError::PeriodNotChunk`],
/// [`EpisodeError::T0NotChunk`], [`EpisodeError::StepsNotChunk`],
/// [`EpisodeError::NoActionSteps`], [`EpisodeError::TooManyActionSteps`],
/// [`EpisodeError::BeforeOrigin`], [`EpisodeError::OffGrid`],
/// [`EpisodeError::ForeignPrevious`], [`EpisodeError::ChunkIndexNotIncreasing`],
/// [`EpisodeError::RepeatedT0`] for a `t0` equal to the previous one, [`EpisodeError::Late`]
/// for an earlier one. [`EpisodeError::Overflow`] when a checked grid product does not fit.
pub fn verify_chunk_binding(
    envelope: &EpisodeEnvelopeV2,
    binding: &ChunkBinding,
    chunk: &ChunkFacts,
    previous: Option<&BindingState>,
) -> Result<BindingState, EpisodeError> {
    let envelope_sha256 = envelope.sha256();
    if binding.envelope_sha256 != envelope_sha256 {
        return Err(EpisodeError::EnvelopeHashMismatch);
    }
    if binding.epoch != envelope.epoch {
        return Err(EpisodeError::EpochMismatch { binding: binding.epoch, envelope: envelope.epoch });
    }
    if binding.period != envelope.period {
        return Err(EpisodeError::PeriodNotEnvelope);
    }
    if binding.period != chunk.period {
        return Err(EpisodeError::PeriodNotChunk);
    }
    if binding.t0 != chunk.t0 {
        return Err(EpisodeError::T0NotChunk);
    }
    if binding.n_action_steps != chunk.n_action_steps {
        return Err(EpisodeError::StepsNotChunk { binding: binding.n_action_steps, chunk: chunk.n_action_steps });
    }
    if binding.n_action_steps == 0 {
        return Err(EpisodeError::NoActionSteps);
    }
    if binding.n_action_steps > MAX_ACTION_STEPS {
        return Err(EpisodeError::TooManyActionSteps { n: binding.n_action_steps });
    }
    require_on_grid(envelope.origin_ns, envelope.period, binding.t0)?;
    if let Some(prev) = previous {
        if prev.envelope_sha256 != envelope_sha256 || prev.epoch != binding.epoch {
            return Err(EpisodeError::ForeignPrevious);
        }
        if binding.chunk_index <= prev.chunk_index {
            return Err(EpisodeError::ChunkIndexNotIncreasing { previous: prev.chunk_index, got: binding.chunk_index });
        }
        if binding.t0 == prev.t0 {
            return Err(EpisodeError::RepeatedT0);
        }
        if rational_lt(binding.t0, prev.t0)? {
            return Err(EpisodeError::Late);
        }
    }
    Ok(BindingState { envelope_sha256, epoch: binding.epoch, chunk_index: binding.chunk_index, t0: binding.t0 })
}

/// `t0` is on the grid iff some integer `k >= 0` satisfies
/// `t0_num_ns * period_den == (origin_ns * period_den + k * period_num_ns) * t0_den`.
///
/// This is the identity of Ferric's `smolvla-ferromotion-v3` interop section, in its divisibility
/// form: `d = t0_num_ns * period_den - origin_ns * period_den * t0_den` must be `>= 0` and
/// `period_num_ns * t0_den` must divide it. Every product is checked `u128`, and a product that
/// does not fit is [`EpisodeError::Overflow`] rather than a rewritten, smaller expression, so both
/// sides of the interop refuse the same inputs. `d < 0` is [`EpisodeError::BeforeOrigin`].
fn require_on_grid(origin_ns: u64, period: NsRational, t0: NsRational) -> Result<(), EpisodeError> {
    let lhs = mul_u128(u128::from(t0.num_ns), u128::from(period.den))?;
    let base = mul_u128(mul_u128(u128::from(origin_ns), u128::from(period.den))?, u128::from(t0.den))?;
    if lhs < base {
        return Err(EpisodeError::BeforeOrigin);
    }
    let step = mul_u128(u128::from(period.num_ns), u128::from(t0.den))?;
    if step == 0 || (lhs - base) % step != 0 {
        return Err(EpisodeError::OffGrid);
    }
    Ok(())
}

/// Split strict `key value` text into its values in `keys` order.
fn parse_record<'a, const N: usize>(
    text: &'a str,
    header: &str,
    prefix: &str,
    keys: &[&str; N],
) -> Result<[&'a str; N], EpisodeError> {
    if text.is_empty() {
        return Err(EpisodeError::MissingLine);
    }
    let Some(body) = text.strip_suffix('\n') else {
        return Err(EpisodeError::MissingNewline);
    };
    let lines: Vec<&str> = body.split('\n').collect();
    let first = lines.first().copied().unwrap_or("");
    if first != header {
        return Err(if first.starts_with(prefix) {
            EpisodeError::UnknownVersion
        } else {
            EpisodeError::UnknownHeader
        });
    }
    let mut values = [""; N];
    let mut at = 0usize;
    for line in &lines[1..] {
        if at == N {
            return Err(match line_key(line) {
                Some(key) if keys.contains(&key) => EpisodeError::DuplicateLine,
                _ => EpisodeError::TrailingBytes,
            });
        }
        let Some((key, value)) = line.split_once(' ') else {
            return Err(EpisodeError::UnknownLine);
        };
        if key != keys[at] {
            return Err(if keys[..at].contains(&key) {
                EpisodeError::DuplicateLine
            } else if keys[at + 1..].contains(&key) {
                if lines[1..].iter().any(|l| line_key(l) == Some(keys[at])) {
                    EpisodeError::ReorderedLine
                } else {
                    EpisodeError::MissingLine
                }
            } else {
                EpisodeError::UnknownLine
            });
        }
        values[at] = value;
        at += 1;
    }
    if at != N {
        return Err(EpisodeError::MissingLine);
    }
    Ok(values)
}

fn line_key(line: &str) -> Option<&str> {
    line.split_once(' ').map(|(key, _)| key)
}

/// Canonical unsigned decimal: ASCII digits only, no sign, no leading zero except `0` itself.
fn parse_decimal(s: &str) -> Result<u64, EpisodeError> {
    let bytes = s.as_bytes();
    if bytes.is_empty() || !bytes.iter().all(u8::is_ascii_digit) || (bytes.len() > 1 && bytes[0] == b'0') {
        return Err(EpisodeError::BadDecimal);
    }
    let mut value = 0u64;
    for &b in bytes {
        value = value
            .checked_mul(10)
            .and_then(|v| v.checked_add(u64::from(b - b'0')))
            .ok_or(EpisodeError::Overflow)?;
    }
    Ok(value)
}

fn hex_digit(b: u8) -> Result<u8, EpisodeError> {
    match b {
        b'0'..=b'9' => Ok(b - b'0'),
        b'a'..=b'f' => Ok(b - b'a' + 10),
        _ => Err(EpisodeError::BadHex),
    }
}

/// Exactly 16 lowercase hex digits.
fn parse_hex_u64(s: &str) -> Result<u64, EpisodeError> {
    let bytes = s.as_bytes();
    if bytes.len() != 16 {
        return Err(EpisodeError::BadHex);
    }
    let mut value = 0u64;
    for &b in bytes {
        value = (value << 4) | u64::from(hex_digit(b)?);
    }
    Ok(value)
}

/// Exactly 64 lowercase hex digits.
fn parse_hex_32(s: &str) -> Result<[u8; 32], EpisodeError> {
    let bytes = s.as_bytes();
    if bytes.len() != 64 {
        return Err(EpisodeError::BadHex);
    }
    let mut out = [0u8; 32];
    for (slot, pair) in out.iter_mut().zip(bytes.as_chunks::<2>().0) {
        *slot = (hex_digit(pair[0])? << 4) | hex_digit(pair[1])?;
    }
    Ok(out)
}

fn hex_lower(bytes: &[u8]) -> String {
    const HEX: &[u8; 16] = b"0123456789abcdef";
    let mut s = String::with_capacity(bytes.len() * 2);
    for &b in bytes {
        s.push(char::from(HEX[usize::from(b >> 4)]));
        s.push(char::from(HEX[usize::from(b & 15)]));
    }
    s
}

// ---- Full state, version 1 -----------------------------------------------------------------------
//
// `Sim::state_bytes` keeps its meaning: the clock, the mode, `exact_timing`, the ledger, the
// delivery ring, `inject`, `touched` and `as_of`, and nothing else. The full state below wraps
// those exact bytes and adds the net and every neuron, so a restored simulation continues bit for
// bit where the exported one stopped.

/// Magic that opens [`Sim::full_state_bytes`]. The trailing NUL keeps it from being a text prefix.
pub const FULL_STATE_MAGIC: &[u8] = b"ferromorphic-sim-state\0";
/// The only full-state version this crate writes or reads.
pub const FULL_STATE_VERSION: u32 = 1;

/// Why [`Sim::from_full_state`] refused its input. Nothing is partially restored.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum FullStateError {
    /// The bytes end before a field the layout requires.
    Truncated,
    /// The first bytes are not [`FULL_STATE_MAGIC`].
    BadMagic,
    /// A version other than [`FULL_STATE_VERSION`].
    UnknownVersion {
        /// The version found.
        got: u32,
    },
    /// The trailing SHA-256 does not match the bytes before it.
    ChecksumMismatch,
    /// The neuron model tag is not the one of the type being restored.
    WrongModel,
    /// A neuron record is not [`NeuronState::STATE_LEN`] bytes for the type being restored.
    WrongStateLength {
        /// Record length found.
        got: u32,
        /// Record length of the type being restored.
        want: u32,
    },
    /// A flag, presence, mode or enum byte outside its defined values.
    BadValue,
    /// A length does not fit this platform's `usize`, or a count disagrees with another.
    Inconsistent,
    /// The CSR topology is malformed: offsets, a postsynaptic index, or a delay past `max_delay`.
    InvalidNet,
    /// The ring, `inject`, `touched` or `as_of` disagree with the net.
    InvalidRing,
    /// Bytes are left over between the last field and the checksum.
    TrailingBytes,
    /// [`Sim::new`] or [`Sim::with_exact_timing`] refused the restored configuration.
    Sim(SimError),
    /// The restored clock fails [`Sim::revalidate_public_clock`].
    Clock(TimebaseError),
}

impl core::fmt::Display for FullStateError {
    fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        match self {
            Self::Truncated => f.write_str("full state ends before a required field"),
            Self::BadMagic => f.write_str("not a ferromorphic full state"),
            Self::UnknownVersion { got } => write!(f, "full state version {got} is not 1"),
            Self::ChecksumMismatch => f.write_str("full state checksum does not match its bytes"),
            Self::WrongModel => f.write_str("full state holds a different neuron model"),
            Self::WrongStateLength { got, want } => {
                write!(f, "neuron record is {got} bytes, this model's is {want}")
            }
            Self::BadValue => f.write_str("a flag, presence, mode or enum byte is out of range"),
            Self::Inconsistent => f.write_str("a length or count in the full state is inconsistent"),
            Self::InvalidNet => f.write_str("the network topology in the full state is malformed"),
            Self::InvalidRing => f.write_str("the delivery state disagrees with the network"),
            Self::TrailingBytes => f.write_str("bytes follow the last full-state field"),
            Self::Sim(err) => write!(f, "restored configuration refused: {err}"),
            Self::Clock(err) => write!(f, "restored clock refused: {err}"),
        }
    }
}

impl std::error::Error for FullStateError {}

/// A neuron model whose complete state can be written and read back bit for bit.
///
/// The record is every field of the model, parameters and dynamic state alike, in declaration
/// order: an `f64` as its little-endian bits, a `u32` little-endian, a `bool` as one byte `0` or
/// `1`, an enum as one byte tag, and a nested model as its own record in place. Every
/// [`Neuron`] in this crate implements it, and every one of them is a plain `Copy` struct whose
/// fields are all public, so these fields are the whole state: nothing is cached elsewhere.
pub trait NeuronState: Neuron {
    /// Model tag written into the full state, so one model's bytes cannot load as another's.
    const STATE_MODEL: &'static str;
    /// Bytes in one record.
    const STATE_LEN: usize;
    /// Append exactly [`NeuronState::STATE_LEN`] bytes.
    fn put_state(&self, out: &mut Vec<u8>);
    /// Read one record of exactly [`NeuronState::STATE_LEN`] bytes.
    ///
    /// # Errors
    ///
    /// [`FullStateError::Truncated`] or [`FullStateError::TrailingBytes`] for a wrong length,
    /// [`FullStateError::BadValue`] for a bool or enum byte outside its values.
    fn take_state(bytes: &[u8]) -> Result<Self, FullStateError>;
}

struct StateReader<'a> {
    bytes: &'a [u8],
    at: usize,
}

impl<'a> StateReader<'a> {
    fn new(bytes: &'a [u8]) -> Self {
        Self { bytes, at: 0 }
    }
    fn take(&mut self, n: usize) -> Result<&'a [u8], FullStateError> {
        let end = self.at.checked_add(n).ok_or(FullStateError::Truncated)?;
        if end > self.bytes.len() {
            return Err(FullStateError::Truncated);
        }
        let out = &self.bytes[self.at..end];
        self.at = end;
        Ok(out)
    }
    fn u8(&mut self) -> Result<u8, FullStateError> {
        Ok(self.take(1)?[0])
    }
    fn u32(&mut self) -> Result<u32, FullStateError> {
        let mut b = [0u8; 4];
        b.copy_from_slice(self.take(4)?);
        Ok(u32::from_le_bytes(b))
    }
    fn u64(&mut self) -> Result<u64, FullStateError> {
        let mut b = [0u8; 8];
        b.copy_from_slice(self.take(8)?);
        Ok(u64::from_le_bytes(b))
    }
    fn f64(&mut self) -> Result<f64, FullStateError> {
        Ok(f64::from_bits(self.u64()?))
    }
    fn flag(&mut self) -> Result<bool, FullStateError> {
        match self.u8()? {
            0 => Ok(false),
            1 => Ok(true),
            _ => Err(FullStateError::BadValue),
        }
    }
    fn len(&mut self) -> Result<usize, FullStateError> {
        usize::try_from(self.u64()?).map_err(|_| FullStateError::Inconsistent)
    }
    /// A count of items of `item` bytes each, refused before allocating if the rest cannot hold it.
    fn count(&mut self, item: usize) -> Result<usize, FullStateError> {
        let n = self.len()?;
        let need = n.checked_mul(item).ok_or(FullStateError::Truncated)?;
        if need > self.bytes.len() - self.at {
            return Err(FullStateError::Truncated);
        }
        Ok(n)
    }
    fn opt_u64(&mut self) -> Result<Option<u64>, FullStateError> {
        if self.flag()? { Ok(Some(self.u64()?)) } else { Ok(None) }
    }
    fn finish(&self) -> Result<(), FullStateError> {
        if self.at == self.bytes.len() { Ok(()) } else { Err(FullStateError::TrailingBytes) }
    }
}

fn put_f64(out: &mut Vec<u8>, value: f64) {
    out.extend(value.to_bits().to_le_bytes());
}
fn put_u32(out: &mut Vec<u8>, value: u32) {
    out.extend(value.to_le_bytes());
}
fn put_u64(out: &mut Vec<u8>, value: u64) {
    out.extend(value.to_le_bytes());
}

/// The in-place record codec shared by top-level and nested models.
trait StateCodec: Sized {
    const LEN: usize;
    fn put(&self, out: &mut Vec<u8>);
    fn get(r: &mut StateReader<'_>) -> Result<Self, FullStateError>;
}

macro_rules! state_codec {
    (@put $out:ident, $value:expr, f64) => { put_f64($out, $value) };
    (@put $out:ident, $value:expr, u32) => { put_u32($out, $value) };
    (@put $out:ident, $value:expr, bool) => { $out.push(u8::from($value)) };
    (@put $out:ident, $value:expr, [$ty:ty]) => { StateCodec::put(&$value, $out) };
    (@get $r:ident, f64) => { $r.f64()? };
    (@get $r:ident, u32) => { $r.u32()? };
    (@get $r:ident, bool) => { $r.flag()? };
    (@get $r:ident, [$ty:ty]) => { <$ty as StateCodec>::get($r)? };
    (@len f64) => { 8 };
    (@len u32) => { 4 };
    (@len bool) => { 1 };
    (@len [$ty:ty]) => { <$ty as StateCodec>::LEN };
    ($model:ty, $tag:literal, { $($field:ident : $kind:tt),* $(,)? }) => {
        impl StateCodec for $model {
            const LEN: usize = 0 $(+ state_codec!(@len $kind))*;
            fn put(&self, out: &mut Vec<u8>) {
                $(state_codec!(@put out, self.$field, $kind);)*
            }
            fn get(r: &mut StateReader<'_>) -> Result<Self, FullStateError> {
                // A struct literal evaluates its fields in the order written, which is the order
                // `put` wrote them.
                Ok(Self { $($field: state_codec!(@get r, $kind)),* })
            }
        }
        impl NeuronState for $model {
            const STATE_MODEL: &'static str = $tag;
            const STATE_LEN: usize = <$model as StateCodec>::LEN;
            fn put_state(&self, out: &mut Vec<u8>) {
                StateCodec::put(self, out);
            }
            fn take_state(bytes: &[u8]) -> Result<Self, FullStateError> {
                let mut r = StateReader::new(bytes);
                let value = <$model as StateCodec>::get(&mut r)?;
                r.finish()?;
                Ok(value)
            }
        }
    };
}

impl StateCodec for crate::hh::Integrator {
    const LEN: usize = 1;
    fn put(&self, out: &mut Vec<u8>) {
        out.push(match self {
            Self::ExponentialEuler => 0,
            Self::ForwardEuler => 1,
            Self::Rk4 => 2,
        });
    }
    fn get(r: &mut StateReader<'_>) -> Result<Self, FullStateError> {
        match r.u8()? {
            0 => Ok(Self::ExponentialEuler),
            1 => Ok(Self::ForwardEuler),
            2 => Ok(Self::Rk4),
            _ => Err(FullStateError::BadValue),
        }
    }
}

impl StateCodec for crate::convert::Reset {
    const LEN: usize = 1;
    fn put(&self, out: &mut Vec<u8>) {
        out.push(match self {
            Self::ToZero => 0,
            Self::BySubtraction => 1,
        });
    }
    fn get(r: &mut StateReader<'_>) -> Result<Self, FullStateError> {
        match r.u8()? {
            0 => Ok(Self::ToZero),
            1 => Ok(Self::BySubtraction),
            _ => Err(FullStateError::BadValue),
        }
    }
}

state_codec!(crate::neuron::Lif, "lif", {
    tau_m: f64, v_rest: f64, v_th: f64, v_reset: f64, r_m: f64, t_ref: f64, v: f64, refractory: f64,
});
state_codec!(crate::neuron::IntegrateAndFire, "integrate-and-fire", { c: f64, v_th: f64, v_reset: f64, v: f64 });
state_codec!(crate::neuron::AdaptiveLif, "adaptive-lif", {
    lif: [crate::neuron::Lif], theta_0: f64, tau_a: f64, beta: f64, theta: f64,
});
state_codec!(crate::neuron::Izhikevich, "izhikevich", {
    a: f64, b: f64, c: f64, d: f64, v: f64, u: f64, substeps: u32,
});
state_codec!(crate::hh::HodgkinHuxley, "hodgkin-huxley", {
    c_m: f64, g_na: f64, g_k: f64, g_leak: f64, e_na: f64, e_k: f64, e_leak: f64, v: f64, m: f64, h: f64,
    n: f64, area_cm2: f64, integrator: [crate::hh::Integrator], substeps: u32, v_detect: f64,
    detect_reset: f64, armed: bool,
});
state_codec!(crate::hh::ReducedHh, "reduced-hh", {
    c_m: f64, g_na: f64, g_k: f64, g_leak: f64, e_na: f64, e_k: f64, e_leak: f64, v: f64, n: f64,
    h_intercept: f64, h_slope: f64, area_cm2: f64, substeps: u32, v_detect: f64, detect_reset: f64, armed: bool,
});
state_codec!(crate::convert::SpikingRelu, "spiking-relu", {
    c: f64, v_th: f64, v: f64, reset: [crate::convert::Reset], floor_at_zero: bool,
});
state_codec!(crate::exponential::Qif, "qif", {
    tau_m: f64, v_rest: f64, v_c: f64, r_m: f64, v_peak: f64, v_reset: f64, t_ref: f64, v: f64, refractory: f64,
});
state_codec!(crate::exponential::Theta, "theta", {
    tau: f64, i_ref: f64, bias: f64, v_mid: f64, v_scale: f64, theta: f64, substeps: u32,
});
state_codec!(crate::exponential::Eif, "eif", {
    c: f64, g_l: f64, e_l: f64, v_t: f64, delta_t: f64, v_peak: f64, v_reset: f64, t_ref: f64, v: f64,
    refractory: f64, substeps: u32,
});
state_codec!(crate::exponential::AdEx, "adex", {
    eif: [crate::exponential::Eif], a: f64, tau_w: f64, b: f64, w: f64,
});

/// The parts of [`Sim::state_bytes`], read back.
struct CoreState {
    dt: f64,
    mode: Mode,
    t: u64,
    epoch: u64,
    origin_ns: Option<u64>,
    period_ns: Option<u64>,
    exact_timing: bool,
    ledger: Ledger,
    ring: Vec<Vec<(u32, f64)>>,
    inject: Vec<f64>,
    touched: Vec<u32>,
    as_of: Vec<u64>,
}

fn read_core(bytes: &[u8]) -> Result<CoreState, FullStateError> {
    let mut r = StateReader::new(bytes);
    let dt = r.f64()?;
    let mode = match r.u8()? {
        0 => Mode::Clocked,
        1 => Mode::EventDriven,
        _ => return Err(FullStateError::BadValue),
    };
    let t = r.u64()?;
    let epoch = r.u64()?;
    let origin_ns = r.opt_u64()?;
    let period_ns = r.opt_u64()?;
    let exact_timing = r.flag()?;
    let ledger = Ledger {
        syn_ops: r.u64()?,
        syn_fetches: r.u64()?,
        neuron_updates_idle: r.u64()?,
        neuron_updates_driven: r.u64()?,
        spikes_out: r.u64()?,
        reads: r.u64()?,
    };
    let slots = r.count(8)?;
    let mut ring = Vec::with_capacity(slots);
    for _ in 0..slots {
        let n = r.count(12)?;
        let mut slot = Vec::with_capacity(n);
        for _ in 0..n {
            slot.push((r.u32()?, r.f64()?));
        }
        ring.push(slot);
    }
    let n = r.count(8)?;
    let inject = (0..n).map(|_| r.f64()).collect::<Result<Vec<_>, _>>()?;
    let n = r.count(4)?;
    let touched = (0..n).map(|_| r.u32()).collect::<Result<Vec<_>, _>>()?;
    let n = r.count(8)?;
    let as_of = (0..n).map(|_| r.u64()).collect::<Result<Vec<_>, _>>()?;
    r.finish()?;
    Ok(CoreState { dt, mode, t, epoch, origin_ns, period_ns, exact_timing, ledger, ring, inject, touched, as_of })
}

fn read_net(r: &mut StateReader<'_>) -> Result<Net, FullStateError> {
    let n = r.len()?;
    let n_syn = r.len()?;
    let max_delay = r.u32()?;
    let offsets = n.checked_add(1).ok_or(FullStateError::Inconsistent)?;
    let need = offsets
        .checked_mul(8)
        .and_then(|a| n_syn.checked_mul(16).and_then(|b| a.checked_add(b)))
        .ok_or(FullStateError::Truncated)?;
    if need > r.bytes.len() - r.at {
        return Err(FullStateError::Truncated);
    }
    let offset = (0..offsets)
        .map(|_| r.len())
        .collect::<Result<Vec<_>, _>>()?;
    let post = (0..n_syn).map(|_| r.u32()).collect::<Result<Vec<_>, _>>()?;
    let w = (0..n_syn).map(|_| r.f64()).collect::<Result<Vec<_>, _>>()?;
    let delay = (0..n_syn).map(|_| r.u32()).collect::<Result<Vec<_>, _>>()?;
    if offset[0] != 0 || offset[n] != n_syn || offset.windows(2).any(|p| p[0] > p[1]) {
        return Err(FullStateError::InvalidNet);
    }
    if post.iter().any(|&p| p as usize >= n) || delay.iter().any(|&d| d > max_delay) {
        return Err(FullStateError::InvalidNet);
    }
    Ok(Net { n, offset, post, w, delay, n_syn, max_delay })
}

impl<N: NeuronState> Sim<N> {
    /// Version-1 full state: everything [`Sim::from_full_state`] needs to continue this
    /// simulation bit for bit.
    ///
    /// Unlike [`Sim::state_bytes`], which is unchanged and still excludes them, this covers the
    /// net and every neuron. Layout, all little-endian:
    ///
    /// 1. [`FULL_STATE_MAGIC`], then [`FULL_STATE_VERSION`] as `u32`.
    /// 2. The model tag [`NeuronState::STATE_MODEL`]: `u32` length, then its bytes.
    /// 3. The exact [`Sim::state_bytes`] of this simulation: `u64` length, then the bytes.
    /// 4. The net: `n`, `n_syn` (`u64`), `max_delay` (`u32`), the `n + 1` CSR offsets (`u64`),
    ///    then `post` (`u32`), weight bits (`u64`) and `delay` (`u32`) for every synapse. The net
    ///    is the topology, the weights and the delays; [`Net`] holds no plastic or other dynamic
    ///    synapse state, and a [`Sim`] has none outside its delivery ring, which item 3 covers.
    /// 5. The neurons: count (`u64`), record length (`u32`), then each record of
    ///    [`NeuronState::put_state`].
    /// 6. The SHA-256 of every byte before it.
    ///
    /// The same state produces the same bytes.
    #[must_use]
    pub fn full_state_bytes(&self) -> Vec<u8> {
        let mut out = Vec::new();
        out.extend_from_slice(FULL_STATE_MAGIC);
        put_u32(&mut out, FULL_STATE_VERSION);
        put_u32(&mut out, N::STATE_MODEL.len() as u32);
        out.extend_from_slice(N::STATE_MODEL.as_bytes());
        let core = self.state_bytes();
        put_u64(&mut out, core.len() as u64);
        out.extend_from_slice(&core);
        let net = &self.net;
        put_u64(&mut out, net.n as u64);
        put_u64(&mut out, net.n_syn as u64);
        put_u32(&mut out, net.max_delay);
        for &o in &net.offset {
            put_u64(&mut out, o as u64);
        }
        for &p in &net.post {
            put_u32(&mut out, p);
        }
        for &w in &net.w {
            put_f64(&mut out, w);
        }
        for &d in &net.delay {
            put_u32(&mut out, d);
        }
        put_u64(&mut out, self.neurons.len() as u64);
        put_u32(&mut out, N::STATE_LEN as u32);
        for neuron in &self.neurons {
            neuron.put_state(&mut out);
        }
        let digest = crate::reservoir::sha256(&out);
        out.extend_from_slice(&digest);
        out
    }

    /// Build a simulation from [`Sim::full_state_bytes`].
    ///
    /// The checks run in this order and the first failure is returned: magic, version, checksum,
    /// model tag and record length, then every field. The restored configuration goes through
    /// [`Sim::new`] and, when exact timing was on, [`Sim::with_exact_timing`], so it is refused
    /// for the same reasons a freshly built one would be, and its clock must pass
    /// [`Sim::revalidate_public_clock`]. The ring must have `max_delay + 1` slots and deliveries
    /// only to neurons that exist; `inject` and `as_of` must have one entry per neuron and
    /// `touched` only valid indexes.
    ///
    /// # Errors
    ///
    /// A [`FullStateError`] naming the first check that failed. A truncated input is usually
    /// [`FullStateError::ChecksumMismatch`], because the checksum is checked before the fields.
    pub fn from_full_state(bytes: &[u8]) -> Result<Self, FullStateError> {
        let head = FULL_STATE_MAGIC.len();
        if bytes.len() < head || &bytes[..head] != FULL_STATE_MAGIC {
            return Err(if bytes.len() < head && FULL_STATE_MAGIC.starts_with(bytes) {
                FullStateError::Truncated
            } else {
                FullStateError::BadMagic
            });
        }
        let mut r = StateReader::new(bytes);
        r.take(head)?;
        let version = r.u32()?;
        if version != FULL_STATE_VERSION {
            return Err(FullStateError::UnknownVersion { got: version });
        }
        if bytes.len() < r.at + 32 {
            return Err(FullStateError::Truncated);
        }
        let (body, digest) = bytes.split_at(bytes.len() - 32);
        if crate::reservoir::sha256(body) != digest {
            return Err(FullStateError::ChecksumMismatch);
        }
        let mut r = StateReader { bytes: body, at: r.at };
        let tag_len = usize::try_from(r.u32()?).map_err(|_| FullStateError::Inconsistent)?;
        if r.take(tag_len)? != N::STATE_MODEL.as_bytes() {
            return Err(FullStateError::WrongModel);
        }
        let core_len = r.len()?;
        let core = read_core(r.take(core_len)?)?;
        let net = read_net(&mut r)?;
        let count = r.len()?;
        let record = r.u32()?;
        if usize::try_from(record).ok() != Some(N::STATE_LEN) {
            return Err(FullStateError::WrongStateLength { got: record, want: N::STATE_LEN as u32 });
        }
        let total = count.checked_mul(N::STATE_LEN).ok_or(FullStateError::Truncated)?;
        let records = r.take(total)?;
        r.finish()?;
        let neurons = records
            .chunks_exact(N::STATE_LEN.max(1))
            .take(count)
            .map(N::take_state)
            .collect::<Result<Vec<_>, _>>()?;
        if neurons.len() != count {
            return Err(FullStateError::Inconsistent);
        }
        let n = net.n;
        if core.ring.len() != net.max_delay as usize + 1
            || core.ring.iter().flatten().any(|&(post, _)| post as usize >= n)
            || core.inject.len() != n
            || core.as_of.len() != n
            || core.touched.iter().any(|&i| i as usize >= n)
        {
            return Err(FullStateError::InvalidRing);
        }
        let mut sim = Sim::new(net, neurons, core.dt, core.mode).map_err(FullStateError::Sim)?;
        if core.exact_timing {
            sim = sim.with_exact_timing().map_err(FullStateError::Sim)?;
        }
        sim.ledger = core.ledger;
        sim.t = core.t;
        sim.epoch = core.epoch;
        sim.origin_ns = core.origin_ns;
        sim.period_ns = core.period_ns;
        sim.ring = core.ring;
        sim.inject = core.inject;
        sim.touched = core.touched;
        sim.as_of = core.as_of;
        sim.revalidate_public_clock().map_err(FullStateError::Clock)?;
        Ok(sim)
    }
}

#[cfg(test)]
mod tests {
    use super::{Mode, Sim, SimError};
    use crate::net::NetBuilder;
    use crate::neuron::{Izhikevich, Lif, Neuron};

    fn chain(n: usize, w: f64, delay: u32) -> crate::net::Net {
        let mut b = NetBuilder::new(n);
        for i in 0..n - 1 {
            b.connect(i as u32, i as u32 + 1, w, delay).unwrap();
        }
        b.build()
    }

    /// The claim the two-mode design rests on.
    #[test]
    fn the_two_modes_produce_the_same_spike_train() {
        let net = chain(6, 20e-3, 2);
        let proto = Lif { t_ref: 2e-3, ..Lif::default() };
        let dt = 1e-4; // t_ref is exactly 20 ticks, so the refractory boundary is not the variable
        let mut ext = vec![0.0; 6];
        ext[0] = 3e-9;

        let mut a = Sim::new(net.clone(), vec![proto; 6], dt, Mode::Clocked).unwrap();
        let mut b = Sim::new(net, vec![proto; 6], dt, Mode::EventDriven).unwrap();
        let ta = a.run(4_000, &ext);
        let tb = b.run(4_000, &ext);

        assert!(ta.len() > 20, "only {} spikes; the test would prove nothing", ta.len());
        assert_eq!(ta.spikes(), tb.spikes(), "the two modes disagreed");
    }

    /// And the point of having both: the event-driven run does strictly less work for the same
    /// answer, and the ledger says how much less.
    #[test]
    fn the_event_driven_run_does_less_work_for_the_same_answer() {
        let net = chain(6, 20e-3, 2);
        let proto = Lif::default();
        let dt = 1e-4;
        let mut ext = vec![0.0; 6];
        ext[0] = 3e-9;

        let mut a = Sim::new(net.clone(), vec![proto; 6], dt, Mode::Clocked).unwrap();
        let mut b = Sim::new(net, vec![proto; 6], dt, Mode::EventDriven).unwrap();
        a.run(4_000, &ext);
        b.run(4_000, &ext);

        assert_eq!(a.ledger.syn_ops, b.ledger.syn_ops, "the same synapses did the same work");
        assert!(
            b.ledger.neuron_updates() < a.ledger.neuron_updates() / 4,
            "event-driven did {} updates against clocked {}",
            b.ledger.neuron_updates(),
            a.ledger.neuron_updates()
        );
        // The clocked run's idle fraction IS the case for the hardware, stated as a number.
        let idle = a.ledger.idle_fraction().unwrap();
        assert!(idle > 0.8, "clocked idle fraction was only {idle}");
        assert_eq!(b.ledger.neuron_updates_idle, 0, "event-driven updated an idle neuron");
    }

    /// The refusal, which is the safety property. Izhikevich is not exact over gaps, so an
    /// event-driven simulation of it is not built at all rather than built and quietly wrong.
    #[test]
    fn an_inexact_model_cannot_be_run_event_driven() {
        let net = chain(3, 20e-3, 1);
        let cells = vec![Izhikevich::regular_spiking(); 3];
        const { assert!(!Izhikevich::EXACT_OVER_GAPS) };
        assert_eq!(
            Sim::new(net.clone(), cells.clone(), 1e-4, Mode::EventDriven).err(),
            Some(SimError::NotExactOverGaps)
        );
        assert!(Sim::new(net, cells, 1e-4, Mode::Clocked).is_ok(), "clocked must still work");
    }

    #[test]
    fn a_neuron_count_mismatch_is_refused() {
        let net = chain(4, 1e-3, 0);
        let err = Sim::new(net, vec![Lif::default(); 3], 1e-4, Mode::Clocked).unwrap_err();
        assert_eq!(err, SimError::WrongNeuronCount { got: 3, want: 4 });
    }

    /// Delay has to actually delay. A synapse with `d` ticks must land `d + 1` ticks after the
    /// spike — one tick for the spike to be emitted, `d` for the axon.
    #[test]
    fn a_delayed_synapse_delivers_when_it_says_it_will() {
        let mut b = NetBuilder::new(2);
        // A weight large enough that one arriving spike fires the target immediately.
        b.connect(0, 1, 30e-3, 5).unwrap();
        let net = b.build();
        let dt = 1e-4;
        let proto = Lif { t_ref: 0.0, ..Lif::default() };
        let mut sim = Sim::new(net, vec![proto; 2], dt, Mode::Clocked).unwrap();

        let mut ext = vec![0.0; 2];
        ext[0] = 5e-9;
        let train = sim.run(2_000, &ext);
        let src = train.of(0);
        let dst = train.of(1);
        assert!(!src.is_empty() && !dst.is_empty(), "{} / {}", src.len(), dst.len());
        assert_eq!(dst[0].t, src[0].t + 1 + 5, "first arrival was not at +6 ticks");
    }

    /// A readout is charged, and in event-driven mode it reports the present rather than the last
    /// tick a neuron happened to be touched.
    #[test]
    fn reading_potentials_costs_the_ledger_and_reports_the_present() {
        let net = chain(4, 1e-3, 0);
        let proto = Lif { v: -40e-3, ..Lif::default() };
        let dt = 1e-4;
        let mut sim = Sim::new(net, vec![proto; 4], dt, Mode::EventDriven).unwrap();
        sim.run(2_000, &[]);
        assert_eq!(sim.ledger.reads, 0, "nothing was read yet");
        let v = sim.read_potentials();
        assert_eq!(sim.ledger.reads, 4);
        // 2,000 ticks of 0.1 ms is 200 ms, TEN membrane constants, so the residual is
        // 25 mV * exp(-10) = 1.1e-6 V and a 1e-5 V tolerance is comfortable. The first draft ran
        // five time constants and demanded 1e-4 V, which the physics cannot deliver: the residual
        // there is 1.7e-4 V. The test was wrong about the exponential, not the code.
        for (i, &x) in v.iter().enumerate() {
            assert!((x - (-65e-3)).abs() < 1e-5, "neuron {i} held a stale {x} V");
        }
    }

    /// An empty external slice means no current, and must not be read as a zero-length network.
    #[test]
    fn an_empty_external_current_is_allowed() {
        let net = chain(3, 1e-3, 0);
        let mut sim = Sim::new(net, vec![Lif::default(); 3], 1e-4, Mode::Clocked).unwrap();
        let train = sim.run(100, &[]);
        assert!(train.is_empty(), "a quiet network fired");
        assert_eq!(sim.ledger.neuron_updates_idle, 300);
    }

    #[test]
    #[should_panic(expected = "external current has")]
    fn a_wrong_length_external_current_panics_rather_than_driving_half_the_network() {
        let net = chain(4, 1e-3, 0);
        let mut sim = Sim::new(net, vec![Lif::default(); 4], 1e-4, Mode::Clocked).unwrap();
        sim.step(&[1e-9, 1e-9]);
    }

    /// Determinism across runs, which every claim in this crate depends on.
    #[test]
    fn the_same_network_run_twice_gives_the_same_spikes() {
        let net = chain(8, 18e-3, 3);
        let proto = Lif::default();
        let mut ext = vec![0.0; 8];
        ext[0] = 4e-9;
        let run = || {
            let mut s = Sim::new(net.clone(), vec![proto; 8], 1e-4, Mode::Clocked).unwrap();
            s.run(3_000, &ext)
        };
        assert_eq!(run().spikes(), run().spikes());
    }

    // ---- exact spike timing ------------------------------------------------------------------

    /// Spikes of neuron `source` in a train.
    fn count_of(train: &crate::spike::Train, source: u32) -> usize {
        train.spikes().iter().filter(|s| s.source == source).count()
    }

    #[test]
    fn with_exact_timing_a_driven_neuron_fires_at_its_closed_form_rate_at_any_tick() {
        // One LIF under 3 nA for one second. Its interval is τ ln 2 + t_ref = 15.863 ms, the first
        // spike comes one t_ref early, so it fires ⌊(1 s + t_ref)/isi⌋ = 63 times — 63.17 before
        // the floor, clear of a whole number.
        let cell = Lif::default();
        let isi = cell.isi(3e-9).unwrap();
        let exact = ((1.0 + cell.t_ref) / isi).floor() as usize;
        assert_eq!(exact, 63);
        assert!(((1.0 + cell.t_ref) / isi).fract() > 0.1 && ((1.0 + cell.t_ref) / isi).fract() < 0.9);
        for (ticks, dt) in [(10_000u64, 1e-4), (1_000, 1e-3), (400, 2.5e-3), (200, 5e-3)] {
            for mode in [Mode::Clocked, Mode::EventDriven] {
                let net = NetBuilder::new(1).build();
                let mut sim = Sim::new(net, vec![cell], dt, mode).unwrap().with_exact_timing().unwrap();
                assert!(sim.exact_timing());
                assert_eq!(sim.run(ticks, &[3e-9]).len(), exact, "dt = {dt}, {mode:?}");
            }
            // Without it the interval is rounded up to the grid: ⌈charge/dt⌉ + ⌈t_ref/dt⌉ ticks,
            // the first spike after ⌈charge/dt⌉. Derived here, not typed.
            let charge = ((isi - cell.t_ref) / dt).ceil() as u64;
            let period = charge + (cell.t_ref / dt).ceil() as u64;
            let on_the_grid = ((ticks - charge) / period + 1) as usize;
            let mut sim = Sim::new(NetBuilder::new(1).build(), vec![cell], dt, Mode::Clocked).unwrap();
            assert!(!sim.exact_timing());
            assert_eq!(sim.run(ticks, &[3e-9]).len(), on_the_grid, "dt = {dt} on the grid");
            assert!(on_the_grid <= exact);
            if dt >= 1e-3 {
                assert!(on_the_grid < exact, "dt = {dt}: the grid should cost spikes");
            }
        }
    }

    #[test]
    fn every_spike_inside_a_tick_is_posted() {
        // Neuron 0 is driven hard enough to fire more than once a tick; neuron 1 is a counter —
        // no leak to speak of, a threshold it never reaches — so its potential is the number of
        // deliveries it received.
        let fast = Lif { t_ref: 1e-4, ..Lif::default() };
        let counter = Lif { tau_m: 1e9, v_th: 1.0, ..Lif::default() };
        let mut b = NetBuilder::new(2);
        b.connect(0, 1, 1e-3, 0).unwrap();
        let (dt, ticks) = (1e-3, 150u64);
        let isi = fast.isi(60e-9).unwrap();
        assert!(isi < dt, "the fixture needs more than one spike a tick: isi = {isi}");
        let want = (ticks as f64 * dt + fast.t_ref) / isi;
        assert!(want.fract() > 0.1 && want.fract() < 0.9, "{want} is too near a whole number to test a count");
        let want = want.floor() as usize;
        for mode in [Mode::Clocked, Mode::EventDriven] {
            let mut sim = Sim::new(b.clone().build(), vec![fast, counter], dt, mode).unwrap().with_exact_timing().unwrap();
            let train = sim.run(ticks, &[60e-9, 0.0]);
            assert_eq!(count_of(&train, 0), want, "{mode:?}");
            assert!(want > ticks as usize, "{want} spikes in {ticks} ticks");
            assert_eq!(sim.ledger.spikes_out, want as u64);
            // One more tick delivers the last of them.
            sim.step(&[60e-9, 0.0]);
            let delivered = (sim.read_potentials()[1] - counter.v_rest) / 1e-3;
            assert!((delivered - want as f64).abs() < 1e-6, "{mode:?}: {delivered} deliveries for {want} spikes");
            assert_eq!(count_of(&train, 1), 0);
        }
    }

    #[test]
    fn the_two_modes_agree_with_exact_timing() {
        // A chain in which each spike fires the next neuron at the very start of a tick, and the
        // driver's interval (4.01 ticks) keeps landing deliveries on the tick a 4-tick refractory
        // period ends — where 0.0004 − 4 × 0.0001 is 2.7e-20, not zero, and a catch-up that
        // jumped the period in one subtraction would disagree with the clocked run about whether
        // the neuron was still refractory.
        let dt = 1e-4;
        let mut r = 4e-4f64;
        for _ in 0..4 {
            r -= r.min(dt);
        }
        assert!(r > 0.0, "the fixture depends on this rounding: {r}");
        let net = chain(6, 20e-3, 2);
        let mut cells = vec![Lif { t_ref: 4e-4, ..Lif::default() }; 6];
        cells[0].t_ref = 2e-4;
        let mut ext = vec![0.0; 6];
        ext[0] = 150e-9;
        let mut a = Sim::new(net.clone(), cells.clone(), dt, Mode::Clocked).unwrap().with_exact_timing().unwrap();
        let mut b = Sim::new(net, cells, dt, Mode::EventDriven).unwrap().with_exact_timing().unwrap();
        let (ta, tb) = (a.run(4_000, &ext), b.run(4_000, &ext));
        assert!(count_of(&ta, 5) > 100, "only {} spikes reached the end of the chain", count_of(&ta, 5));
        assert!(count_of(&ta, 1) < count_of(&ta, 0), "no delivery was ever refused as refractory");
        assert_eq!(ta.spikes(), tb.spikes(), "the two modes disagreed");
        for (va, vb) in a.read_potentials().iter().zip(b.read_potentials()) {
            assert!((va - vb).abs() < 1e-12, "{va} against {vb}");
        }
        assert_eq!(a.ledger.syn_ops, b.ledger.syn_ops);
        assert!(b.ledger.neuron_updates() < a.ledger.neuron_updates());
    }

    #[test]
    fn with_exact_timing_a_long_quiet_gap_is_jumped_by_exactly_its_own_length() {
        // The two earlier tests keep every neuron busy, so a catch-up never has much quiet to
        // jump. Here neuron 0 fires about every forty ticks and the cell it drives is given just
        // over half the voltage it needs, so whether it fires on the SECOND bump is decided by
        // how much of the first has leaked away in between — which is exactly what the quiet part
        // of a gap integrates, and what a catch-up that skipped it would keep.
        let dt = 1e-4;
        let proto = Lif { t_ref: 5e-4, ..Lif::default() };
        let drive = 9e-9;
        // The driver's interval in ticks, MEASURED rather than typed, and the fixture's arithmetic
        // derived from it.
        let gap = {
            let mut probe = proto;
            let mut ticks = 0u64;
            while probe.step_exact(dt, drive).unwrap() == 0 {
                ticks += 1;
                assert!(ticks < 10_000, "the driver never fired at {drive} A");
            }
            ticks
        };
        assert!((30..80).contains(&gap), "the driver fires every {gap} ticks");
        let (span, decay) = (proto.v_th - proto.v_rest, (-(gap as f64) * dt / proto.tau_m).exp());
        let bump = 0.53 * span;
        assert!(bump < span, "one bump alone must not fire the cell");
        assert!(2.0 * bump > span, "two bumps with NO leak between them must fire it");
        assert!(bump * (1.0 + decay) < span, "two bumps with the leak must NOT: {decay}");
        let mut b = NetBuilder::new(2);
        b.connect(0, 1, bump, 0).unwrap();
        let ext = vec![drive, 0.0];
        let mut clocked = Sim::new(b.clone().build(), vec![proto; 2], dt, Mode::Clocked).unwrap().with_exact_timing().unwrap();
        let mut driven = Sim::new(b.build(), vec![proto; 2], dt, Mode::EventDriven).unwrap().with_exact_timing().unwrap();
        let (ta, tb) = (clocked.run(4_000, &ext), driven.run(4_000, &ext));
        let (driver, follower) = (count_of(&ta, 0), count_of(&ta, 1));
        assert!(follower > 5, "the driven cell fired {follower} times");
        assert!(follower * 2 < driver, "it fired on {follower} of {driver} bumps, so the leak decided little");
        assert_eq!(ta.spikes(), tb.spikes(), "the two modes disagreed");
        // And the potentials agree after the run's quiet tail: a catch-up one tick too long shows
        // up here as a factor exp(-dt/tau) that no spike time need have noticed.
        let (va, vb) = (clocked.read_potentials(), driven.read_potentials());
        for (a, b) in va.iter().zip(&vb) {
            assert!((a - b).abs() < 1e-15, "{a} against {b}");
        }
        // That comparison is only worth anything on a neuron that is NOT sitting at its resting
        // potential — where any amount of extra decay changes nothing at all, and where the
        // follower above lands, because it resets to rest when it fires. So: one bump and then
        // silence, against the closed form the membrane must be on when the run ends.
        let mut b = NetBuilder::new(2);
        b.connect(0, 1, bump, 0).unwrap();
        let ticks = 200u64;
        let mut quiet = Sim::new(b.build(), vec![proto; 2], dt, Mode::EventDriven).unwrap().with_exact_timing().unwrap();
        let mut when = None;
        for t in 0..ticks {
            // The driver is fed until it fires once, and then the network is left alone.
            let now = if when.is_none() { vec![drive, 0.0] } else { vec![0.0, 0.0] };
            if quiet.step(&now).contains(&0) {
                when = Some(t);
            }
        }
        let when = when.expect("the driver never fired");
        // Delivered at the tick after it fired, and decaying from the end of that tick onward.
        let elapsed = (ticks - when - 1) as f64 * dt;
        let want = proto.v_rest + bump * (-elapsed / proto.tau_m).exp();
        assert!(want - proto.v_rest > 1e-4, "the bump had decayed to rest, so this compares nothing");
        let got = quiet.read_potentials()[1];
        assert!((got - want).abs() < 1e-15, "the caught-up potential is {got} for a closed form of {want}");
    }

    #[test]
    fn exact_timing_is_refused_where_it_cannot_be_kept() {
        const { assert!(!Izhikevich::EXACT_TIMING && Lif::EXACT_TIMING && crate::neuron::AdaptiveLif::EXACT_TIMING) };
        let cells = vec![Izhikevich::regular_spiking(); 3];
        let sim = Sim::new(chain(3, 20e-3, 1), cells, 1e-4, Mode::Clocked).unwrap();
        assert_eq!(sim.with_exact_timing().err(), Some(SimError::NoExactTiming));
        for dt in [0.0, -1e-4, f64::NAN, f64::INFINITY] {
            let sim = Sim::new(chain(3, 20e-3, 1), vec![Lif::default(); 3], dt, Mode::Clocked).unwrap();
            assert_eq!(sim.with_exact_timing().err(), Some(SimError::BadTick), "dt = {dt}");
        }
        assert!(SimError::NoExactTiming.to_string().contains("inside a tick"));
        assert!(SimError::BadTick.to_string().contains("positive"));
        // The default hook is `step`, counted: an Izhikevich cell reports one spike where `step`
        // reports true, and the LIF's hook is its exact solver.
        let (mut a, mut b) = (Izhikevich::regular_spiking(), Izhikevich::regular_spiking());
        let mut spikes = 0;
        for _ in 0..2_000 {
            let counted = a.step_counted(1e-3, 10.0).unwrap();
            assert_eq!(counted, u32::from(b.step(1e-3, 10.0)));
            spikes += counted;
        }
        assert!(spikes > 3, "the comparison never saw a spike");
        let (mut a, mut b) = (Lif::default(), Lif::default());
        assert_eq!(a.step_counted(0.1, 3e-9), b.step_exact(0.1, 3e-9));
        assert_eq!(a.step_counted(0.1, 3e-9), Some(6));
        assert_eq!(a.step_counted(0.1, f64::NAN), None);
    }

    #[test]
    #[should_panic(expected = "refused a step")]
    fn with_exact_timing_a_non_finite_current_is_a_panic_not_a_silent_tick() {
        let mut sim = Sim::new(NetBuilder::new(1).build(), vec![Lif::default()], 1e-3, Mode::Clocked).unwrap().with_exact_timing().unwrap();
        sim.step(&[f64::NAN]);
    }

    /// Pins the catch-up against the ticks that actually passed, twice in a row. Every other
    /// event-driven test keeps its neurons busy, so a neuron's `as_of` is always the tick it was
    /// last updated on and a gap is never more than a delivery apart; here one neuron is never
    /// touched at all, so the whole elapsed run is one jump. That exposes three things the suite
    /// could not see: the tick every neuron is DATED from when the simulation is built, whether a
    /// gap in ticks becomes seconds by multiplying or by dividing, and which tick a catch-up
    /// leaves the neuron dated as of. The neuron starts below threshold and only decays, so the
    /// jump cannot spike, and both readings are the same operations in the same order as the
    /// membrane's own, so they are equalities.
    #[test]
    fn an_untouched_neuron_is_caught_up_over_exactly_the_ticks_that_have_passed() {
        let dt = 1e-3;
        let proto = Lif { v: -55e-3, ..Lif::default() };
        let mut sim = Sim::new(NetBuilder::new(1).build(), vec![proto], dt, Mode::EventDriven).unwrap();
        let decay = (-(5.0 * dt) / proto.tau_m).exp();
        sim.run(5, &[]);
        let after_five = proto.v_rest + (proto.v - proto.v_rest) * decay;
        assert_eq!(sim.read_potentials()[0], after_five);
        // A second read five ticks later jumps five more, not four: the catch-up dates the neuron
        // as of the tick it reached, which is the tick the simulation is ON.
        sim.run(5, &[]);
        let after_ten = proto.v_rest + (after_five - proto.v_rest) * decay;
        assert_eq!(sim.read_potentials()[0], after_ten);
        assert!(after_ten < after_five && after_ten > proto.v_rest, "{after_ten} against {after_five}");
    }

    /// Pins where a refractory catch-up stops at both ends. The refractory period is five and a
    /// HALF ticks here, so rounding it up and rounding it down land on different ticks — at the
    /// two-millisecond default and a 0.1 ms tick it is exactly twenty ticks and they do not, which
    /// is why `the_two_modes_produce_the_same_spike_train` says so in a comment and cannot see
    /// this. Four things are pinned: that the refractory part is jumped separately from the quiet
    /// part, that its length is rounded UP, that the quiet part is the REMAINDER rather than the
    /// whole gap, and that a gap shorter than the period stops at the current tick instead of
    /// running the countdown out. The last of those is invisible in the potential — it is the
    /// countdown itself — so the countdown is read.
    #[test]
    fn a_refractory_catch_up_rounds_up_to_a_tick_and_stops_at_the_current_tick() {
        let dt = 1e-4;
        let proto = Lif { t_ref: 5.5e-4, v_reset: -55e-3, ..Lif::default() };
        assert!((proto.t_ref / dt).fract() > 0.4, "the fixture needs a fractional refractory period");
        let settle = |quiet_ticks: u64| -> (f64, f64) {
            let mut sim =
                Sim::new(NetBuilder::new(1).build(), vec![proto], dt, Mode::EventDriven).unwrap();
            let mut spent = 0u64;
            while !sim.step(&[3e-9]).contains(&0) {
                spent += 1;
                assert!(spent < 10_000, "the cell never fired");
            }
            // The drive is withdrawn, so nothing touches the cell again and the gap is exactly
            // `quiet_ticks` long when the readout catches it up.
            for _ in 0..quiet_ticks {
                sim.step(&[0.0]);
            }
            let v = sim.read_potentials()[0];
            let left = sim.neurons[0].refractory;
            (v, left)
        };
        // A gap LONGER than the period: six of its fifty ticks are refractory — 5.5 rounded up —
        // and the other forty-four are integrated, once.
        let remainder = 50.0 * dt - 6.0 * dt;
        let (v, left) = settle(50);
        assert_eq!(v, proto.v_rest + (proto.v_reset - proto.v_rest) * (-remainder / proto.tau_m).exp());
        assert_eq!(left, proto.t_ref - 6.0 * dt);
        assert!(v < proto.v_th && v > proto.v_rest, "the jump must decay without firing: {v}");
        // A gap SHORTER than the period: the jump stops at the current tick, and what is left of
        // the countdown is still to run.
        let (v, left) = settle(3);
        assert_eq!(v, proto.v_reset);
        assert_eq!(left, proto.t_ref - 3.0 * dt);
    }

    /// Pins the two counters nothing else reads: a weight FETCH for every delivery, and a neuron
    /// held up only by an external current counted as DRIVEN work rather than idle. The suite's
    /// only statement about the split is `idle_fraction() > 0.8` on a clocked run, which a mutant
    /// that bills external drive as idle satisfies even more comfortably; and `syn_fetches` was
    /// read by no test in this module at all, while it is the counter the crate's whole position
    /// on energy rests on. All three numbers are exact integer counts.
    #[test]
    fn every_delivery_is_billed_as_a_fetch_and_an_external_drive_is_billed_as_driven_work() {
        let dt = 1e-4;
        let ticks = 5_000u64;
        let proto = Lif::default();
        let mut bld = NetBuilder::new(2);
        bld.connect(0, 1, 5e-3, 0).unwrap();
        let mut sim = Sim::new(bld.build(), vec![proto; 2], dt, Mode::Clocked).unwrap();
        let train = sim.run(ticks, &[3e-9, 0.0]);
        // A spike of neuron 0 at tick `t` is delivered at `t + 1`, so the ones at the very last
        // tick of the run are still in the ring when it ends.
        let landed = train.of(0).iter().filter(|s| s.t + 1 < ticks).count() as u64;
        assert!(landed > 20, "only {landed} deliveries; the count would prove little");
        assert_eq!(sim.ledger.syn_ops, landed);
        assert_eq!(sim.ledger.syn_fetches, landed, "a delivery was billed as an operation but not as a fetch");
        // Neuron 0 is held up by a current and nothing else, on every tick; neuron 1 is driven
        // only on the ticks a spike reaches it.
        assert_eq!(sim.ledger.neuron_updates_driven, ticks + landed);
        assert_eq!(sim.ledger.neuron_updates_idle, ticks - landed);
    }

    /// Pins that the external-current scan does not queue a neuron the delivery loop has already
    /// queued. The guard is only reachable when the volts arriving at a neuron SUM to zero — the
    /// running total is what the loop tests — and every fixture in this module has one delivery
    /// per target per tick, so the guard was never exercised. In event-driven mode the queue IS
    /// the update list, so a duplicate entry steps that neuron twice inside one tick: the two
    /// modes then disagree, and the ledger over-counts. Every neuron here carries a current, so
    /// every neuron is queued on every tick — once.
    #[test]
    fn the_external_current_scan_never_queues_a_neuron_that_is_already_queued() {
        let dt = 1e-4;
        let ticks = 6_000u64;
        let proto = Lif::default();
        let mut bld = NetBuilder::new(3);
        bld.connect(0, 2, 12e-3, 0).unwrap();
        bld.connect(1, 2, -12e-3, 0).unwrap();
        let mut clocked = Sim::new(bld.clone().build(), vec![proto; 3], dt, Mode::Clocked).unwrap();
        let mut driven = Sim::new(bld.build(), vec![proto; 3], dt, Mode::EventDriven).unwrap();
        let ext = [3e-9, 3e-9, 2.5e-9];
        let ta = clocked.run(ticks, &ext);
        let tb = driven.run(ticks, &ext);
        // Neurons 0 and 1 are identical cells under an identical current, so they fire together
        // and their two weights cancel exactly at neuron 2.
        assert_eq!(driven.ledger.syn_ops % 2, 0, "the two presynaptic cells did not fire in step");
        assert!(driven.ledger.syn_ops > 60, "only {} deliveries", driven.ledger.syn_ops);
        assert_eq!(ta.spikes(), tb.spikes(), "the two modes disagreed");
        assert_eq!(driven.ledger.neuron_updates_driven, 3 * ticks);
    }

    /// Pins the tick a spike is STAMPED with, against a bare neuron stepped by hand. Every timing
    /// test in this module compares one spike time with another — a delivery against its source, a
    /// clocked train against an event-driven one — and all of those hold when every stamp in the
    /// run is shifted by the same tick. This one fixes the origin.
    #[test]
    fn a_spike_is_stamped_with_the_tick_it_fired_on() {
        let dt = 1e-3;
        let proto = Lif::default();
        let drive = 3e-9;
        let mut probe = proto;
        let mut first = 0u64;
        while !probe.step(dt, drive) {
            first += 1;
            assert!(first < 10_000, "the probe never fired");
        }
        let mut sim = Sim::new(NetBuilder::new(1).build(), vec![proto], dt, Mode::Clocked).unwrap();
        let train = sim.run(200, &[drive]);
        assert!(train.len() > 5, "only {} spikes", train.len());
        assert_eq!(train.spikes()[0].t, first);
        assert!(train.spikes().last().unwrap().t < 200, "a spike was stamped past the end of the run");
    }

    /// Pins what a reset does and what it does NOT do. `reset_state` was called by no test in this
    /// module, so both halves of its contract were unread: that every neuron goes back to rest,
    /// and that the ledger — a record of what the hardware already did — survives.
    #[test]
    fn a_reset_returns_every_neuron_to_rest_and_keeps_the_ledger() {
        let dt = 1e-4;
        let proto = Lif { v_reset: -60e-3, ..Lif::default() };
        let mut bld = NetBuilder::new(3);
        bld.connect(0, 1, 20e-3, 2).unwrap();
        bld.connect(1, 2, 20e-3, 2).unwrap();
        let mut sim = Sim::new(bld.build(), vec![proto; 3], dt, Mode::Clocked).unwrap();
        sim.run(1_000, &[3e-9, 0.0, 0.0]);
        let paid = sim.ledger;
        assert!(paid.syn_ops > 0 && paid.spikes_out > 0 && paid.neuron_updates() > 0, "{paid:?}");
        assert!(
            sim.neurons.iter().any(|c| c.v != c.v_rest || c.refractory != 0.0),
            "every neuron was already at rest, so a reset that did nothing would look the same"
        );
        sim.reset_state();
        assert_eq!(sim.ledger, paid, "the run had already paid for the first half");
        for (i, cell) in sim.neurons.iter().enumerate() {
            assert_eq!(cell.v, cell.v_rest, "neuron {i} kept its potential");
            assert_eq!(cell.refractory, 0.0, "neuron {i} kept its refractory countdown");
        }
        // And the deliveries still in flight went with it: a quiet run after the reset is silent.
        let after = sim.run(500, &[]);
        assert!(after.is_empty(), "{} spikes after a reset into silence", after.len());
        assert_eq!(sim.ledger.syn_ops, paid.syn_ops, "a delivery outlived the reset");
        assert_eq!(sim.t, 1_500, "reset_state kept the clock");
        assert_eq!(sim.epoch, 0, "reset_state kept the episode");
    }

    /// A new episode is tick zero and a new epoch. Resetting neurons is not that.
    #[test]
    fn an_episode_starts_at_tick_zero_and_rejects_the_previous_epoch() {
        let dt = 1e-4;
        let mut sim = Sim::new(chain(2, 1e-3, 0), vec![Lif::default(); 2], dt, Mode::Clocked).unwrap();
        sim.run(10, &[3e-9, 0.0]);
        let paid = sim.ledger;
        let clock = sim.t;
        assert!(clock > 0 && paid.neuron_updates() > 0);
        sim.reset_state();
        assert_eq!((sim.t, sim.epoch, sim.ledger.neuron_updates()), (clock, 0, paid.neuron_updates()));
        let dt_bits = sim.dt.to_bits();
        // 1e-4 s is the forward product of 100_000 ns, and it is not the product of 1000 ns.
        assert!(matches!(
            sim.episode_start(1_000, 1_000),
            Err(super::TimebaseError::DtPeriodMismatch { .. })
        ));
        assert_eq!((sim.t, sim.epoch, sim.origin_ns, sim.period_ns, sim.dt.to_bits()), (clock, 0, None, None, dt_bits));
        let epoch = sim.episode_start(1_000, 100_000).unwrap();
        assert_eq!(epoch, 1);
        assert_eq!(sim.t, 0);
        assert_eq!(sim.epoch, 1);
        assert_eq!(sim.origin_ns, Some(1_000));
        assert_eq!(sim.period_ns, Some(100_000));
        assert_eq!(sim.dt.to_bits(), dt_bits, "episode_start does not rewrite dt");
        assert_eq!(sim.ledger.neuron_updates(), paid.neuron_updates());
        assert!(sim.accept_event(0, 0).is_err());
        assert!(sim.accept_event(1, 0).is_ok());
        sim.run(4, &[]);
        assert_eq!(sim.t, 4);
        sim.reset_state();
        let kept = sim.ledger.neuron_updates();
        assert_eq!((sim.t, sim.epoch, sim.period_ns, sim.origin_ns), (4, 1, Some(100_000), Some(1_000)));
        assert!(kept > paid.neuron_updates());
        assert_eq!(sim.episode_start(0, 100_000).unwrap(), 2);
        assert_eq!(sim.ledger.neuron_updates(), kept, "episode_start keeps the operation ledger");
        assert_eq!(sim.t, 0);
        assert!(sim.accept_event(1, 0).is_err());
        let k = super::ticks_per_action(0.5, 0.125).unwrap();
        assert_eq!(k, 4);
        assert_eq!(super::action_tick(3, k).unwrap(), 12);
        assert!(super::ticks_per_action(0.3, 0.1).is_err());
        assert!(super::ticks_per_action(0.125, 0.5).is_err());
        assert!(super::action_tick(u64::MAX, 2).is_err());
        sim.epoch = u64::MAX;
        let t_before = sim.t;
        let origin_before = sim.origin_ns;
        assert!(matches!(sim.episode_start(9, 100_000), Err(super::TimebaseError::EpochOverflow)));
        assert_eq!((sim.epoch, sim.t, sim.origin_ns), (u64::MAX, t_before, origin_before));
    }

    /// A tick that cannot schedule its delay does not move the membrane or the clock.
    #[test]
    fn a_step_that_would_overflow_changes_nothing() {
        let mut sim = Sim::new(chain(2, 30e-3, 5), vec![Lif::default(); 2], 1e-4, Mode::Clocked)
            .unwrap();
        sim.t = u64::MAX - 5;
        let v = sim.neurons[0].v;
        let paid = sim.ledger;
        let err = sim.try_step(&[5e-9, 0.0]).unwrap_err();
        assert!(matches!(err, super::TimebaseError::Overflow { .. }));
        assert_eq!(sim.t, u64::MAX - 5);
        assert_eq!(sim.neurons[0].v, v);
        assert_eq!(sim.ledger, paid);
        assert!(sim.ring.iter().all(|slot| slot.is_empty()));
    }

    /// 1000 ns is valid only with the bits of `(1000 as f64) * 1e-9`.
    /// `dt = 0.1` with that period is refused. The product does not round-trip to 1000 as an `f64`.
    #[test]
    fn a_thousand_nanoseconds_matches_only_its_forward_product() {
        let nominal = super::nominal_seconds(1_000).unwrap();
        const ONE_US: u64 = 0x3eb0c6f7a0b5ed8e;
        const TWENTY_MS: u64 = 0x3f947ae147ae147b;
        const TWENTY_MS_OFF: u64 = 0x3f947ae147ae147c;
        assert_eq!(nominal.to_bits(), ONE_US);
        assert_eq!(nominal.to_bits(), (1_000.0_f64 * 1e-9).to_bits());
        assert_ne!(nominal.to_bits(), 1e-6_f64.to_bits());
        assert_ne!(nominal.to_bits(), (1_000.0_f64 * 1e-9 * 1e9).to_bits());
        assert!(super::nominal_seconds(0).is_err());
        assert!(matches!(
            super::Schedule::try_new(0.1, 1_000),
            Err(super::TimebaseError::DtPeriodMismatch { period_ns: 1_000, .. })
        ));
        assert!(matches!(
            super::Schedule::try_new(0.1, 20_000_000),
            Err(super::TimebaseError::DtPeriodMismatch { .. })
        ));
        assert!(matches!(
            super::require_forward_product(TWENTY_MS_OFF, 20_000_000),
            Err(super::TimebaseError::DtPeriodMismatch { nominal_bits: TWENTY_MS, .. })
        ));
        let schedule = super::Schedule::try_new(f64::from_bits(ONE_US), 1_000).unwrap();
        assert_eq!(schedule.dt_bits, ONE_US);
        assert_eq!(super::Schedule::try_new(f64::from_bits(TWENTY_MS), 20_000_000).unwrap().dt_bits, TWENTY_MS);
        assert_eq!(super::tick_stamp_ns(0, 1_000, 3).unwrap(), 3_000);
        assert!(super::tick_stamp_ns(u64::MAX, 1_000, 1).is_err());
        assert!(super::Schedule::try_new(f64::NAN, 1_000).is_err());
        assert!(super::Schedule::try_new(-0.1, 1_000).is_err());
        let hi = 1u64 << 53;
        let collided = hi + 1;
        assert_eq!(super::MAX_EXACT_PERIOD_NS, hi);
        assert_eq!((hi as f64) as u64, hi);
        assert_ne!((collided as f64) as u64, collided);
        assert_eq!((u64::MAX as f64) as u64, u64::MAX, "the cast saturates, so it cannot be the test");
        let shared = super::nominal_seconds(hi).unwrap();
        assert!(super::Schedule::try_new(shared, hi).is_ok());
        assert!(matches!(super::nominal_seconds(collided), Err(super::TimebaseError::InexactPeriod)));
        assert!(matches!(super::nominal_seconds(u64::MAX), Err(super::TimebaseError::InexactPeriod)));
        assert!(matches!(super::Schedule::try_new(shared, collided), Err(super::TimebaseError::InexactPeriod)));
        let mut sim = Sim::new(NetBuilder::new(1).build(), vec![Lif::default()], shared, Mode::Clocked).unwrap();
        sim.period_ns = Some(u64::MAX);
        assert!(matches!(sim.revalidate_public_clock(), Err(super::TimebaseError::InexactPeriod)));
        sim.period_ns = None;
        assert!(matches!(sim.episode_start(0, collided), Err(super::TimebaseError::InexactPeriod)));
        assert!(matches!(sim.episode_start(0, u64::MAX), Err(super::TimebaseError::InexactPeriod)));
        assert_eq!((sim.t, sim.epoch, sim.period_ns), (0, 0, None));
        assert_eq!(sim.episode_start(0, hi).unwrap(), 1);
        assert_eq!(sim.period_ns, Some(hi));
        sim.period_ns = Some(collided);
        assert!(matches!(sim.try_step(&[]), Err(super::TimebaseError::InexactPeriod)));
        sim.period_ns = Some(u64::MAX);
        assert!(matches!(sim.revalidate_public_clock(), Err(super::TimebaseError::InexactPeriod)));
        assert_eq!(sim.t, 0, "a refused period does not advance the tick");
    }

    /// The closed-loop receipt records the tick a spike is stamped with, and a delay of zero
    /// is delivered on the following tick. `dt` is shared only when the bits match.
    #[test]
    fn a_step_receipt_records_the_tick_and_refuses_a_different_dt() {
        let dt = 1e-4;
        let mut b = NetBuilder::new(2);
        b.connect(0, 1, 30e-3, 0).unwrap();
        let mut sim = Sim::new(b.build(), vec![Lif { t_ref: 0.0, ..Lif::default() }; 2], dt, Mode::Clocked)
            .unwrap();
        let step = sim.t;
        let fired = sim.step(&[5e-9, 0.0]);
        let receipt = super::StepReceipt::from_step(sim.epoch, step, dt, Mode::Clocked, &fired);
        let text = receipt.to_text();
        let back = super::StepReceipt::from_text(&text).unwrap();
        assert_eq!(back, receipt);
        assert!(text.starts_with("ferromorphic-step 2\n"));
        assert_eq!(super::delivery_step(step, 0).unwrap(), step + 1);
        assert_eq!(super::delivery_step(4, 5).unwrap(), 10);
        assert_eq!(super::step_seconds(step, dt).unwrap(), step as f64 * dt);
        assert!(super::same_dt(dt, dt).is_ok());
        assert!(matches!(
            super::same_dt(dt, dt + dt),
            Err(super::TimebaseError::Mismatch { .. })
        ));
        assert!(super::same_dt(f64::NAN, dt).is_err());
        assert!(super::delivery_step(u64::MAX, 0).is_err());
        assert!(super::accept_event_step(3, 4, 2).is_err());
        assert!(super::accept_event_step(7, 4, 2).is_err());
        assert!(super::accept_event_step(6, 4, 2).is_ok());
        assert_eq!(sim.t, step + 1);
        sim.reset_state();
        assert_eq!(sim.t, step + 1, "reset_state keeps the integer clock");
        let sample = super::StepReceipt {
            epoch: 0,
            step: 4,
            dt_bits: 0.1_f64.to_bits(),
            mode: "clocked",
            spikes: vec![(4, 0), (4, 1)],
        };
        assert_eq!(
            sample.to_text(),
            "ferromorphic-step 2\nepoch 0\nstep 4\ndt_bits 3fb999999999999a\nmode clocked\nspike 4 0\nspike 4 1\n"
        );
        assert_eq!(super::StepReceipt::from_text(&sample.to_text()).unwrap(), sample);
    }

    #[test]
    fn bind_rechecks_the_snapshot_and_a_zero_step_count_stamps_nothing() {
        let dt_bits = (1_000_f64 * 1e-9).to_bits();
        let envelope = super::EpisodeEnvelope::try_new(1, 1, dt_bits, 1_000, 0).unwrap();
        let mut clock = super::ClockSnapshot {
            epoch: 1,
            tick: 40,
            dt_bits,
            period_ns: Some(1_000),
            origin_ns: Some(0),
        };
        assert!(super::bind_v2_timestamps(0, 1_000, 0, Some(envelope), &clock).is_ok());
        assert!(super::bind_v2_timestamps(0, 1_000, 2, Some(envelope), &clock).is_ok());
        clock.tick = 0;
        assert!(super::bind_v2_timestamps(0, 1_000, 1, Some(envelope), &clock).is_ok());
        clock.dt_bits ^= 1;
        assert!(matches!(
            super::bind_v2_timestamps(0, 1_000, 0, Some(envelope), &clock),
            Err(super::TimebaseError::Mismatch { .. })
        ));
        clock.dt_bits = dt_bits;
        clock.epoch = 2;
        assert!(matches!(
            super::bind_v2_timestamps(0, 1_000, 0, Some(envelope), &clock),
            Err(super::TimebaseError::StaleEpoch { .. })
        ));
        assert!(super::bind_v2_timestamps(0, 1_000, 0, None, &clock).is_err());
        let hi = 1u64 << 53;
        let collided = hi + 1;
        let shared = super::nominal_seconds(hi).unwrap().to_bits();
        assert!(super::EpisodeEnvelope::try_new(1, 0, shared, hi, 0).is_ok());
        assert!(matches!(
            super::EpisodeEnvelope::try_new(1, 0, shared, collided, 0),
            Err(super::TimebaseError::InexactPeriod)
        ));
        assert!(matches!(
            super::EpisodeEnvelope::try_new(1, 0, shared, u64::MAX, 0),
            Err(super::TimebaseError::InexactPeriod)
        ));
        clock.period_ns = Some(collided);
        assert!(matches!(
            super::bind_v2_timestamps(0, 1_000, 0, Some(envelope), &clock),
            Err(super::TimebaseError::InexactPeriod)
        ));
        clock.period_ns = Some(1_000);
        assert!(matches!(
            super::bind_v2_timestamps(0, u64::MAX, 0, Some(envelope), &clock),
            Err(super::TimebaseError::InexactPeriod)
        ));
        let empty = include_bytes!("../tools/fixtures/ferric-v2-empty.bin");
        let full = include_bytes!("../tools/fixtures/ferric-v2-nonempty.bin");
        assert_eq!(super::parse_ferric_v2_steps(empty).unwrap(), 0);
        assert_eq!(super::parse_ferric_v2_steps(full).unwrap(), 2);
        let hex = |bytes: [u8; 32]| -> String { bytes.iter().map(|b| format!("{b:02x}")).collect() };
        assert_eq!(hex(super::ferric_v2_digest(empty)), "6295818fa11b85b37ad8054c75e0a1935b0c0cbb5d7e419090c2520a17b1744e");
        assert_eq!(hex(super::ferric_v2_digest(full)), "6d668d7e25c89249c890d895ef15b8fdcbb97dab7a1339a0a97605c6e1172d86");
    }

    /// Bind is a pure check. The receipt text stays byte-for-byte. [`Sim::state_bytes`] covers
    /// the clock, mode, `exact_timing`, ledger, delivery ring, `inject`, `touched`, and `as_of`.
    /// `net` and `neurons` are compared beside it here; `Sim::full_state_bytes` is what covers them.
    #[test]
    fn bind_leaves_the_sim_state_and_the_receipt_bytes() {
        let period = 1_000u64;
        let dt = super::nominal_seconds(period).unwrap();
        let mut builder = NetBuilder::new(2);
        builder.connect(0, 1, 30e-3, 1).unwrap();
        let mut sim = Sim::new(builder.build(), vec![Lif { t_ref: 0.0, ..Lif::default() }; 2], dt, Mode::Clocked)
            .unwrap();
        sim.episode_start(0, period).unwrap();
        let tick = sim.t;
        let fired = sim.try_step(&[5e-9, 0.0]).unwrap();
        let receipt = super::StepReceipt::from_step(sim.epoch, tick, sim.dt, sim.mode, &fired);
        let receipt_bytes = receipt.to_text().into_bytes();
        let state = sim.state_bytes();
        let neurons = sim.neurons.clone();
        let net = sim.net.clone();
        assert!(!state.is_empty());
        let envelope = super::EpisodeEnvelope::try_new(1, sim.epoch, sim.dt.to_bits(), period, 0).unwrap();
        assert_eq!(envelope.to_text().lines().next(), Some("ferromorphic-episode 1"));
        assert_eq!(super::EpisodeEnvelope::from_text(&envelope.to_text()).unwrap(), envelope);
        let clock = sim.clock_snapshot();
        assert!(super::bind_v2_timestamps(0, period, 0, Some(envelope), &clock).is_ok());
        assert_eq!(sim.state_bytes(), state);
        assert_eq!(sim.neurons, neurons);
        assert_eq!(sim.net, net);
        assert_eq!(receipt.to_text().into_bytes(), receipt_bytes);
        assert_eq!(super::StepReceipt::from_text(&receipt.to_text()).unwrap(), receipt);
    }

    #[test]
    fn an_episode_record_refuses_a_broken_line_and_an_inexact_period() {
        let period = 1_000u64;
        let envelope = super::EpisodeEnvelope::try_new(1, 4, super::nominal_seconds(period).unwrap().to_bits(), period, 9)
            .unwrap();
        let text = envelope.to_text();
        assert_eq!(super::EpisodeEnvelope::from_text(&text).unwrap(), envelope);
        let swapped = text.replacen("version 1\nepoch 4", "epoch 4\nversion 1", 1);
        assert_eq!(
            super::EpisodeEnvelope::from_text(&swapped),
            Err(super::TimebaseError::ReorderedLine)
        );
        let duplicated = text.replace("epoch 4\n", "epoch 4\nepoch 4\n");
        assert_eq!(
            super::EpisodeEnvelope::from_text(&duplicated),
            Err(super::TimebaseError::DuplicateLine)
        );
        let missing = text.replace("epoch 4\n", "");
        assert_eq!(
            super::EpisodeEnvelope::from_text(&missing),
            Err(super::TimebaseError::ReorderedLine)
        );
        let truncated = text.lines().take(3).collect::<Vec<_>>().join("\n") + "\n";
        assert_eq!(
            super::EpisodeEnvelope::from_text(&truncated),
            Err(super::TimebaseError::MissingLine)
        );
        let unknown = text.replace("origin_ns 9\n", "origin_ns 9\nnote 1\n");
        assert_eq!(
            super::EpisodeEnvelope::from_text(&unknown),
            Err(super::TimebaseError::UnknownLine)
        );
        let extra = format!("{text}note 1\n");
        assert_eq!(super::EpisodeEnvelope::from_text(&extra), Err(super::TimebaseError::UnknownLine));
        let hi = 1u64 << 53;
        let collided = format!(
            "ferromorphic-episode 1\nversion 1\nepoch 0\ndt_bits {:016x}\nperiod_ns {}\norigin_ns 0\n",
            super::nominal_seconds(hi).unwrap().to_bits(),
            hi + 1
        );
        assert_eq!(
            super::EpisodeEnvelope::from_text(&collided),
            Err(super::TimebaseError::InexactPeriod)
        );
        let mismatch = format!(
            "ferromorphic-episode 1\nversion 1\nepoch 0\ndt_bits {:016x}\nperiod_ns {period}\norigin_ns 0\n",
            0x3eb0c6f7a0b5ed8d_u64
        );
        assert!(matches!(
            super::EpisodeEnvelope::from_text(&mismatch),
            Err(super::TimebaseError::DtPeriodMismatch { .. })
        ));
    }

    // Envelope v2 and the chunk binding. Golden texts were generated outside this crate, with
    // Python `fractions.Fraction` for the rounding and `hashlib` for the hashes.

    use super::{
        ChunkBinding, ChunkFacts, EpisodeEnvelopeV2, EpisodeError, EpisodeRecord, EpisodeRecordError, NsRational,
    };

    const GOLDEN_V2_20MS: &str = include_str!("../tools/fixtures/episode-v2-20ms.txt");
    const GOLDEN_V2_30HZ: &str = include_str!("../tools/fixtures/episode-v2-30hz.txt");
    const GOLDEN_BINDING_FULL: &str = include_str!("../tools/fixtures/chunk-binding-v1-nonempty.txt");
    const GOLDEN_BINDING_EMPTY: &str = include_str!("../tools/fixtures/chunk-binding-v1-empty.txt");
    const GOLDEN_MANIFEST: &str = include_str!("../tools/fixtures/episode-v2-golden.sha256");

    /// The fixed test nonce: bytes `0x00..=0x1f`.
    const TEST_NONCE: [u8; 32] = {
        let mut n = [0u8; 32];
        let mut i = 0;
        while i < 32 {
            n[i] = i as u8;
            i += 1;
        }
        n
    };

    fn rat(num: u64, den: u64) -> NsRational {
        NsRational::try_new(num, den).unwrap()
    }

    fn sha_hex(text: &str) -> String {
        super::hex_lower(&crate::reservoir::sha256(text.as_bytes()))
    }

    fn manifest(name: &str) -> &'static str {
        GOLDEN_MANIFEST
            .lines()
            .find_map(|l| l.strip_suffix(name).and_then(|h| h.strip_suffix("  ")))
            .unwrap()
    }

    fn env_20ms() -> EpisodeEnvelopeV2 {
        EpisodeEnvelopeV2::try_new(1, rat(2_000_000, 1), rat(20_000_000, 1), 0, TEST_NONCE).unwrap()
    }

    fn env_30hz() -> EpisodeEnvelopeV2 {
        EpisodeEnvelopeV2::try_new(1, rat(5_000_000, 3), rat(100_000_000, 3), 0, TEST_NONCE).unwrap()
    }

    /// `(t0_ns, step_duration_ns, n)` from a Ferric codec v2 body. Test-only, same layout as
    /// [`super::parse_ferric_v2_steps`].
    fn ferric_v2_timing(bytes: &[u8]) -> (u64, u64, u32) {
        let mut at = b"FERRIC-SMOLVLA-CHUNK\0".len() + 4;
        super::skip_str(bytes, &mut at).unwrap();
        super::skip_str(bytes, &mut at).unwrap();
        super::skip_exact(bytes, &mut at, 192).unwrap();
        super::skip_str(bytes, &mut at).unwrap();
        let t0 = u64::from_le_bytes(bytes[at..at + 8].try_into().unwrap());
        let step = u64::from_le_bytes(bytes[at + 8..at + 16].try_into().unwrap());
        at += 16;
        (t0, step, super::read_u32(bytes, &mut at).unwrap())
    }

    fn facts_from_ferric(bytes: &[u8]) -> ChunkFacts {
        let (t0, step, n) = ferric_v2_timing(bytes);
        ChunkFacts { t0: NsRational::from_ns(t0), period: NsRational::from_ns(step), n_action_steps: n }
    }

    fn next_u64(rng: &mut crate::rng::Rng) -> u64 {
        (u64::from(rng.next_u32()) << 32) | u64::from(rng.next_u32())
    }

    #[test]
    fn a_v1_envelope_still_reproduces_the_downstream_hash() {
        let period = 2_000_000u64;
        let dt_bits = super::nominal_seconds(period).unwrap().to_bits();
        let v1 = super::EpisodeEnvelope::try_new(1, 1, dt_bits, period, 0).unwrap();
        let text = v1.to_text();
        assert_eq!(
            text,
            "ferromorphic-episode 1\nversion 1\nepoch 1\ndt_bits 3f60624dd2f1a9fc\nperiod_ns 2000000\norigin_ns 0\n"
        );
        assert_eq!(sha_hex(&text), "170e9795fc32875de5a6f6a531e5efd51760b73013e2b1b4fc5e9ab7d4f8091a");
        assert_eq!(EpisodeRecord::from_text(&text), Ok(EpisodeRecord::V1(v1)));
        assert_eq!(EpisodeRecord::V1(v1).to_text(), text);
        // The v1 path is the forward product and the v2 path is one exact rounding. At 2 ms they agree.
        assert_eq!(super::rne_f64_seconds(2_000_000, 1), Ok(dt_bits));
    }

    #[test]
    fn the_in_crate_sha256_meets_the_fips_180_4_vectors() {
        let hex = |data: &[u8]| super::hex_lower(&crate::reservoir::sha256(data));
        assert_eq!(hex(b""), "e3b0c44298fc1c149afbf4c8996fb92427ae41e4649b934ca495991b7852b855");
        assert_eq!(hex(b"abc"), "ba7816bf8f01cfea414140de5dae2223b00361a396177a9cb410ff61f20015ad");
        assert_eq!(
            hex(b"abcdbcdecdefdefgefghfghighijhijkijkljklmklmnlmnomnopnopq"),
            "248d6a61d20638b8e5c026930c3e6039a33ce45964ff2167f6ecedd419db06c1"
        );
        assert_eq!(
            hex(&vec![b'a'; 1_000_000]),
            "cdc76e5c9914fb9281a1c7e284d73e67f1809a48a497200e046d39ccc7112cd0"
        );
    }

    #[test]
    fn rne_seconds_is_one_nearest_even_rounding_of_the_exact_rational() {
        let rne = super::rne_f64_seconds;
        assert_eq!(rne(5_000_000, 3), Ok((1.0_f64 / 600.0).to_bits()));
        assert_eq!(rne(5_000_000, 3), Ok(0x3f5b4e81b4e81b4f));
        assert_eq!(rne(2_000_000, 1), Ok(0.002_f64.to_bits()));
        assert_eq!(rne(2_000_000, 1), Ok(0x3f60624dd2f1a9fc));
        assert_eq!(rne(100_000_000, 3), Ok((1.0_f64 / 30.0).to_bits()));
        assert_eq!(rne(100_000_000, 3), Ok(0x3fa1111111111111));
        assert_eq!(rne(20_000_000, 1), Ok(0x3f947ae147ae147b));
        assert_eq!(rne(1_953_125, 1), Ok(0x3f60000000000000), "2^-9 s is exact");
        assert_eq!(rne(1_000_000_000, 1), Ok(1.0_f64.to_bits()));
        assert_eq!(rne(u64::MAX, 1), Ok(0x42112e0be826d695));
        assert_eq!(rne(1, u64::MAX), Ok(0x3a112e0be826d695));
        assert_eq!(rne(0, 1), Err(EpisodeError::ZeroDuration));
        assert_eq!(rne(1, 0), Err(EpisodeError::ZeroDenominator));
        // Ties and near-ties. Every u64 input is either exact in 44 bits or not dyadic at all, so
        // an exact tie cannot reach the public routine; the shared core is pinned directly.
        let ratio = super::rne_f64_ratio;
        let t = 1u128 << 53;
        assert_eq!(ratio(t + 1, t), Ok(0x3ff0000000000000), "tie to the even 1.0");
        assert_eq!(ratio(t + 3, t), Ok(0x3ff0000000000002), "tie to the even 1 + 2^-51");
        assert_eq!(ratio((t + 1) * (1 << 20) + 1, t << 20), Ok(0x3ff0000000000001), "just above a tie");
        assert_eq!(ratio((t + 1) * (1 << 20) - 1, t << 20), Ok(0x3ff0000000000000), "just below a tie");
        assert_eq!(ratio(2 * t - 1, t), Ok(0x4000000000000000), "rounding carries into the exponent");
        assert_eq!(ratio(3, 1), Ok(3.0_f64.to_bits()));
        assert_eq!(ratio((1 << 55) + 5, 1), Ok(0x4360000000000001), "a set bit past the round bit is sticky");
        assert_eq!(ratio((1 << 55) + 4, 1), Ok(0x4360000000000000), "an integer-part tie goes to even");
        assert_eq!(ratio(1, 1u128 << 127), Ok(0x3800000000000000));
        assert_eq!(ratio(u128::MAX, 1), Ok(0x47f0000000000000));
        assert_eq!(ratio(0, 1), Err(EpisodeError::Overflow));
        assert_eq!(ratio(1, (1u128 << 127) + 1), Err(EpisodeError::Overflow));
    }

    /// Where both operands are exact `f64` integers, one IEEE division is itself correctly
    /// rounded, so it is an independent oracle on that sub-domain.
    #[test]
    fn rne_seconds_matches_one_ieee_division_where_that_division_is_exact() {
        let mut rng = crate::rng::Rng::new(0x5eed_0002);
        for i in 0..20_000 {
            let num = (next_u64(&mut rng) >> (11 + (i % 40))).max(1);
            let den = 1 + next_u64(&mut rng) % 9_007_199;
            let oracle = (num as f64 / (den * 1_000_000_000) as f64).to_bits();
            assert_eq!(super::rne_f64_seconds(num, den), Ok(oracle), "{num}/{den}");
        }
    }

    #[test]
    fn rationals_are_reduced_or_refused() {
        assert_eq!(NsRational::try_new(10, 4), Err(EpisodeError::NotReduced { num_ns: 10, den: 4 }));
        assert_eq!(NsRational::try_new(0, 2), Err(EpisodeError::NotReduced { num_ns: 0, den: 2 }));
        assert_eq!(NsRational::try_new(1, 0), Err(EpisodeError::ZeroDenominator));
        assert_eq!(NsRational::try_new(0, 0), Err(EpisodeError::ZeroDenominator));
        let zero = NsRational::try_new(0, 1).unwrap();
        assert_eq!((zero.num_ns(), zero.den()), (0, 1));
        assert_eq!(NsRational::from_ns(7), rat(7, 1));
        assert_eq!((rat(100_000_000, 3).num_ns(), rat(100_000_000, 3).den()), (100_000_000, 3));
        assert_eq!(super::rational_lt(rat(1, 3), rat(1, 2)), Ok(true));
        assert_eq!(super::rational_lt(rat(1, 2), rat(1, 3)), Ok(false));
        assert_eq!(super::rational_lt(rat(1, 2), rat(1, 2)), Ok(false));
        assert_eq!(super::rational_lt(rat(u64::MAX, 1), rat(u64::MAX - 1, u64::MAX)), Ok(false));
    }

    #[test]
    fn steps_per_action_is_an_exact_integer_or_refused() {
        let spa = super::steps_per_action;
        assert_eq!(spa(rat(100_000_000, 3), rat(5_000_000, 3)), Ok(20));
        assert_eq!(spa(rat(20_000_000, 1), rat(2_000_000, 1)), Ok(10));
        assert_eq!(spa(rat(5_000_000, 3), rat(5_000_000, 3)), Ok(1));
        assert_eq!(spa(rat(100_000_000, 3), rat(2_000_000, 1)), Err(EpisodeError::PeriodNotMultipleOfDt));
        assert_eq!(spa(rat(1, 1), rat(2, 1)), Err(EpisodeError::PeriodNotMultipleOfDt));
        assert_eq!(spa(rat(0, 1), rat(2, 1)), Err(EpisodeError::ZeroDuration));
        assert_eq!(spa(rat(2, 1), rat(0, 1)), Err(EpisodeError::ZeroDuration));
        assert_eq!(spa(rat(u64::MAX, 1), rat(1, u64::MAX)), Err(EpisodeError::Overflow));
        assert_eq!(spa(rat(u64::MAX, 1), rat(1, 1)), Ok(u64::MAX));
        assert_eq!(
            EpisodeEnvelopeV2::try_new(0, rat(0, 1), rat(1, 1), 0, TEST_NONCE),
            Err(EpisodeError::ZeroDuration)
        );
        assert_eq!(
            EpisodeEnvelopeV2::try_new(0, rat(2_000_000, 1), rat(100_000_000, 3), 0, TEST_NONCE),
            Err(EpisodeError::PeriodNotMultipleOfDt)
        );
    }

    #[test]
    fn the_golden_v2_envelopes_are_pinned() {
        let e20 = env_20ms();
        assert_eq!(e20.to_text(), GOLDEN_V2_20MS);
        assert_eq!(sha_hex(GOLDEN_V2_20MS), "dd525f577974d4065d04cb546a1d9636d1006bce40049f630d1275a4448510d3");
        assert_eq!(sha_hex(GOLDEN_V2_20MS), manifest("episode-v2-20ms.txt"));
        assert_eq!(super::hex_lower(&e20.sha256()), manifest("episode-v2-20ms.txt"));
        assert_eq!(e20.steps_per_action(), 10);
        assert_eq!(e20.dt_seconds(), 0.002);
        let e30 = env_30hz();
        assert_eq!(e30.to_text(), GOLDEN_V2_30HZ);
        assert_eq!(sha_hex(GOLDEN_V2_30HZ), "4463c0471d8d4bb0451d3170e9a9dcd337662679225639345427f450b380b6ba");
        assert_eq!(sha_hex(GOLDEN_V2_30HZ), manifest("episode-v2-30hz.txt"));
        assert_eq!(e30.steps_per_action(), 20);
        assert_eq!(e30.dt_bits(), 0x3f5b4e81b4e81b4f);
        assert_eq!(e30.dt_seconds(), 1.0 / 600.0);
        assert_eq!(e30.version(), 2);
        assert_eq!((e30.epoch(), e30.origin_ns(), e30.episode_nonce()), (1, 0, TEST_NONCE));
        assert_eq!((e30.dt(), e30.period()), (rat(5_000_000, 3), rat(100_000_000, 3)));
        for (env, text) in [(e20, GOLDEN_V2_20MS), (e30, GOLDEN_V2_30HZ)] {
            let back = EpisodeEnvelopeV2::from_text(text).unwrap();
            assert_eq!(back, env);
            assert_eq!(back.to_text(), text);
            assert_eq!(EpisodeRecord::from_text(text), Ok(EpisodeRecord::V2(env)));
            assert_eq!(EpisodeRecord::V2(env).to_text(), text);
            assert_eq!(super::EpisodeEnvelope::from_text(text), Err(super::TimebaseError::UnknownLine));
        }
        let mut other = TEST_NONCE;
        other[31] ^= 1;
        let fresh = EpisodeEnvelopeV2::try_new(1, rat(5_000_000, 3), rat(100_000_000, 3), 0, other).unwrap();
        assert_ne!(fresh.sha256(), e30.sha256(), "a fresh nonce is a fresh episode hash");
        let v1 = include_str!("../tools/fixtures/episode-v2-20ms.txt").replace("episode 2", "episode 1");
        assert_eq!(EpisodeEnvelopeV2::from_text(&v1), Err(EpisodeError::UnknownVersion));
        assert_eq!(EpisodeRecord::from_text("ferromorphic-episode 3\n"), Err(EpisodeRecordError::UnknownHeader));
        assert_eq!(EpisodeRecord::from_text(""), Err(EpisodeRecordError::UnknownHeader));
        assert_eq!(
            EpisodeRecord::from_text("ferromorphic-episode 2\n"),
            Err(EpisodeRecordError::V2(EpisodeError::MissingLine))
        );
        assert_eq!(
            EpisodeRecord::from_text("ferromorphic-episode 1\n"),
            Err(EpisodeRecordError::V1(super::TimebaseError::MissingLine))
        );
    }

    #[test]
    fn a_v2_envelope_refuses_every_non_canonical_text() {
        let g = GOLDEN_V2_30HZ;
        let parse = EpisodeEnvelopeV2::from_text;
        let cases: Vec<(String, EpisodeError)> = vec![
            (g.replace("episode 2\n", "episode 3\n"), EpisodeError::UnknownVersion),
            (g.replace("ferromorphic-episode 2\n", "ferromorphic-episodes 2\n"), EpisodeError::UnknownHeader),
            (g.replace("version 2\n", "version 3\n"), EpisodeError::VersionMismatch),
            (g.replace("version 2\n", "version 4294967298\n"), EpisodeError::Overflow),
            (g.replace("version 2\n", "version 02\n"), EpisodeError::BadDecimal),
            (g.replace("epoch 1\n", "epoch +1\n"), EpisodeError::BadDecimal),
            (g.replace("epoch 1\n", "epoch 01\n"), EpisodeError::BadDecimal),
            (g.replace("epoch 1\n", "epoch \n"), EpisodeError::BadDecimal),
            (g.replace("epoch 1\n", "epoch 1 \n"), EpisodeError::BadDecimal),
            (g.replace("epoch 1\n", "epoch  1\n"), EpisodeError::BadDecimal),
            (g.replace("epoch 1\n", "epoch -1\n"), EpisodeError::BadDecimal),
            (g.replace("origin_ns 0\n", "origin_ns 00\n"), EpisodeError::BadDecimal),
            (g.replace("epoch 1\n", "epoch 18446744073709551616\n"), EpisodeError::Overflow),
            (g.replace("3f5b4e81b4e81b4f", "3F5B4E81B4E81B4F"), EpisodeError::BadHex),
            (g.replace("3f5b4e81b4e81b4f", "3f5b4e81b4e81b4"), EpisodeError::BadHex),
            (g.replace("3f5b4e81b4e81b4f", "3f5b4e81b4e81b4e"), EpisodeError::DtBitsMismatch {
                expected: 0x3f5b4e81b4e81b4f,
                got: 0x3f5b4e81b4e81b4e,
            }),
            (g.replace("1c1d1e1f\n", "1c1d1e1F\n"), EpisodeError::BadHex),
            (g.replace("1c1d1e1f\n", "1c1d1e1\n"), EpisodeError::BadHex),
            (g.replace("1c1d1e1f\n", "1c1d1e1f00\n"), EpisodeError::BadHex),
            (g.replace("dt_num_ns 5000000\ndt_den 3\n", "dt_num_ns 10000000\ndt_den 6\n"), EpisodeError::NotReduced {
                num_ns: 10_000_000,
                den: 6,
            }),
            (g.replace("dt_den 3\n", "dt_den 0\n"), EpisodeError::ZeroDenominator),
            (g.replace("period_num_ns 100000000\nperiod_den 3\n", "period_num_ns 0\nperiod_den 1\n"), EpisodeError::ZeroDuration),
            (g.replace("period_num_ns 100000000\n", "period_num_ns 100000001\n"), EpisodeError::PeriodNotMultipleOfDt),
            (g.strip_suffix('\n').unwrap().to_owned(), EpisodeError::MissingNewline),
            (format!("{g}\n"), EpisodeError::TrailingBytes),
            (format!("{g}x\n"), EpisodeError::TrailingBytes),
            (format!("{g}x"), EpisodeError::MissingNewline),
            (format!("{g}epoch 1\n"), EpisodeError::DuplicateLine),
            (g.replace("dt_num_ns 5000000\ndt_den 3\n", "dt_den 3\ndt_num_ns 5000000\n"), EpisodeError::ReorderedLine),
            (g.replace("epoch 1\n", ""), EpisodeError::MissingLine),
            (g.replace("episode_nonce ", "nonce "), EpisodeError::UnknownLine),
            (g.replace("epoch 1\n", "epoch 1\nepoch 1\n"), EpisodeError::DuplicateLine),
            (g.replace("epoch 1\n", "epoch 1\nnote 1\n"), EpisodeError::UnknownLine),
            (g.replace("epoch 1\n", "epoch\t1\n"), EpisodeError::UnknownLine),
            (g.replace("epoch 1\n", "\n"), EpisodeError::UnknownLine),
            (g.replace('\n', "\r\n"), EpisodeError::UnknownVersion),
            (g.lines().take(5).map(|l| format!("{l}\n")).collect(), EpisodeError::MissingLine),
            (String::new(), EpisodeError::MissingLine),
        ];
        for (text, want) in cases {
            assert_eq!(parse(&text), Err(want), "{text:?}");
        }
        assert!(parse(&g.replace("epoch 1\n", "epoch 18446744073709551615\n")).is_ok());
        assert!(parse(&g.replace("origin_ns 0\n", "origin_ns 10\n")).is_ok());
    }

    #[test]
    fn the_golden_chunk_bindings_are_pinned_and_verified() {
        let full = include_bytes!("../tools/fixtures/ferric-v2-nonempty.bin");
        let empty = include_bytes!("../tools/fixtures/ferric-v2-empty.bin");
        let env = env_20ms();
        let mut pinned = Vec::new();
        for (bytes, text, name, n) in [
            (&full[..], GOLDEN_BINDING_FULL, "chunk-binding-v1-nonempty.txt", 2),
            (&empty[..], GOLDEN_BINDING_EMPTY, "chunk-binding-v1-empty.txt", 0),
        ] {
            let facts = facts_from_ferric(bytes);
            assert_eq!(facts, ChunkFacts { t0: rat(1_000_000_000, 1), period: rat(20_000_000, 1), n_action_steps: n });
            let binding = ChunkBinding::for_envelope(&env, 0, facts.t0, n, super::ferric_v2_digest(bytes));
            assert_eq!(binding.to_text(), text);
            assert_eq!(sha_hex(text), manifest(name));
            assert_eq!(super::hex_lower(&binding.sha256()), manifest(name));
            let back = ChunkBinding::from_text(text).unwrap();
            assert_eq!(back, binding);
            assert_eq!(back.to_text(), text);
            assert_eq!(back.envelope_sha256(), env.sha256());
            assert_eq!((back.epoch(), back.chunk_index(), back.n_action_steps()), (1, 0, n));
            assert_eq!((back.t0(), back.period()), (rat(1_000_000_000, 1), rat(20_000_000, 1)));
            assert_eq!(back.chunk_sha256(), super::ferric_v2_digest(bytes));
            pinned.push((binding, facts));
        }
        assert_eq!(sha_hex(GOLDEN_BINDING_FULL), "a16fe7ec9ff4fc20cbc5971e160ad1b724468bac23681474545be39012f3f174");
        assert_eq!(sha_hex(GOLDEN_BINDING_EMPTY), "f9c519d86ad155cc57fba372e4e11d3fb62208802b9f013f8b98d14ddf918f60");
        let state = super::verify_chunk_binding(&env, &pinned[0].0, &pinned[0].1, None).unwrap();
        assert_eq!(state.envelope_sha256(), env.sha256());
        assert_eq!((state.epoch(), state.chunk_index(), state.t0()), (1, 0, rat(1_000_000_000, 1)));
        assert_eq!(
            super::verify_chunk_binding(&env, &pinned[1].0, &pinned[1].1, None),
            Err(EpisodeError::NoActionSteps)
        );
        let parse = ChunkBinding::from_text;
        let g = GOLDEN_BINDING_FULL;
        let cases: Vec<(String, EpisodeError)> = vec![
            (g.replace("binding 1\n", "binding 2\n"), EpisodeError::UnknownVersion),
            (g.replace("ferromorphic-chunk-binding 1\n", "ferromorphic-episode 2\n"), EpisodeError::UnknownHeader),
            (g.replace("dd525f57", "DD525F57"), EpisodeError::BadHex),
            (g.replace("6d668d7e", "6d668d7"), EpisodeError::BadHex),
            (g.replace("t0_den 1\n", "t0_den 2\n"), EpisodeError::NotReduced { num_ns: 1_000_000_000, den: 2 }),
            (g.replace("t0_den 1\n", "t0_den 0\n"), EpisodeError::ZeroDenominator),
            (g.replace("period_num_ns 20000000\n", "period_num_ns 0\n"), EpisodeError::ZeroDuration),
            (g.replace("n_action_steps 2\n", "n_action_steps 4294967296\n"), EpisodeError::Overflow),
            (g.replace("chunk_index 0\n", "chunk_index 00\n"), EpisodeError::BadDecimal),
            (g.replace("chunk_index 0\n", "chunk_index +0\n"), EpisodeError::BadDecimal),
            (g.replace("epoch 1\nchunk_index 0\n", "chunk_index 0\nepoch 1\n"), EpisodeError::ReorderedLine),
            (g.replace("chunk_index 0\n", ""), EpisodeError::MissingLine),
            (g.replace("epoch 1\n", "epoch 1\nepoch 1\n"), EpisodeError::DuplicateLine),
            (format!("{g}\n"), EpisodeError::TrailingBytes),
            (g.strip_suffix('\n').unwrap().to_owned(), EpisodeError::MissingNewline),
        ];
        for (text, want) in cases {
            assert_eq!(parse(&text), Err(want), "{text:?}");
        }
        assert_eq!(
            ChunkBinding::try_new([0; 32], 0, 0, rat(0, 1), rat(0, 1), 1, [0; 32]),
            Err(EpisodeError::ZeroDuration)
        );
    }

    #[test]
    fn the_binding_verifier_refuses_each_rule_with_its_own_variant() {
        let env = env_30hz();
        let verify = super::verify_chunk_binding;
        let period = env.period();
        let t0 = rat(1_000_000_000, 1); // m = 30 on the 30 Hz grid from origin 0.
        let facts = |t0: NsRational, n: u32| ChunkFacts { t0, period, n_action_steps: n };
        let at = |index: u64, t0: NsRational, n: u32| ChunkBinding::for_envelope(&env, index, t0, n, [7; 32]);
        let first = verify(&env, &at(0, t0, 50), &facts(t0, 50), None).unwrap();
        assert_eq!(verify(&env, &at(0, t0, 50), &facts(t0, 50), None), Ok(first), "pure: same inputs, same state");

        let mut nonce = TEST_NONCE;
        nonce[0] = 0xff;
        let other = EpisodeEnvelopeV2::try_new(1, env.dt(), period, 0, nonce).unwrap();
        let foreign = ChunkBinding::for_envelope(&other, 0, t0, 50, [7; 32]);
        assert_eq!(verify(&env, &foreign, &facts(t0, 50), None), Err(EpisodeError::EnvelopeHashMismatch));
        let wrong_epoch = ChunkBinding::try_new(env.sha256(), 2, 0, t0, period, 50, [7; 32]).unwrap();
        assert_eq!(
            verify(&env, &wrong_epoch, &facts(t0, 50), None),
            Err(EpisodeError::EpochMismatch { binding: 2, envelope: 1 })
        );
        let ms20 = rat(20_000_000, 1);
        let wrong_period = ChunkBinding::try_new(env.sha256(), 1, 0, t0, ms20, 50, [7; 32]).unwrap();
        let ms20_facts = ChunkFacts { t0, period: ms20, n_action_steps: 50 };
        assert_eq!(verify(&env, &wrong_period, &ms20_facts, None), Err(EpisodeError::PeriodNotEnvelope));
        assert_eq!(verify(&env, &at(0, t0, 50), &ms20_facts, None), Err(EpisodeError::PeriodNotChunk));
        assert_eq!(
            verify(&env, &at(0, t0, 50), &facts(rat(1_100_000_000, 1), 50), None),
            Err(EpisodeError::T0NotChunk)
        );
        assert_eq!(
            verify(&env, &at(0, t0, 50), &facts(t0, 49), None),
            Err(EpisodeError::StepsNotChunk { binding: 50, chunk: 49 })
        );
        assert_eq!(verify(&env, &at(0, t0, 0), &facts(t0, 0), None), Err(EpisodeError::NoActionSteps));
        assert_eq!(
            verify(&env, &at(0, t0, 51), &facts(t0, 51), None),
            Err(EpisodeError::TooManyActionSteps { n: 51 })
        );
        assert!(verify(&env, &at(0, t0, 1), &facts(t0, 1), None).is_ok());
        let half = rat(50_000_000, 3);
        assert_eq!(verify(&env, &at(0, half, 5), &facts(half, 5), None), Err(EpisodeError::OffGrid));
        let one = rat(100_000_000, 3);
        assert!(verify(&env, &at(0, one, 5), &facts(one, 5), None).is_ok());
        let zero = rat(0, 1);
        assert!(verify(&env, &at(0, zero, 5), &facts(zero, 5), None).is_ok(), "t0 at the origin is m = 0");

        let shifted = EpisodeEnvelopeV2::try_new(1, env.dt(), period, 5, TEST_NONCE).unwrap();
        let s_at = |t0: NsRational| ChunkBinding::for_envelope(&shifted, 0, t0, 5, [7; 32]);
        let s_one = rat(100_000_015, 3);
        assert!(verify(&shifted, &s_at(s_one), &facts(s_one, 5), None).is_ok());
        assert!(verify(&shifted, &s_at(rat(5, 1)), &facts(rat(5, 1), 5), None).is_ok());
        assert_eq!(verify(&shifted, &s_at(rat(4, 1)), &facts(rat(4, 1), 5), None), Err(EpisodeError::BeforeOrigin));
        assert_eq!(verify(&shifted, &s_at(zero), &facts(zero, 5), None), Err(EpisodeError::BeforeOrigin));
        assert_eq!(verify(&shifted, &s_at(rat(14, 3)), &facts(rat(14, 3), 5), None), Err(EpisodeError::BeforeOrigin));
        assert_eq!(verify(&shifted, &s_at(rat(16, 3)), &facts(rat(16, 3), 5), None), Err(EpisodeError::OffGrid));
        assert_eq!(verify(&shifted, &s_at(one), &facts(one, 5), None), Err(EpisodeError::OffGrid));

        let next_t0 = rat(3_100_000_000, 3); // m = 31.
        let second = verify(&env, &at(1, next_t0, 50), &facts(next_t0, 50), Some(&first)).unwrap();
        assert_eq!(second.chunk_index(), 1);
        assert_eq!(
            verify(&env, &at(1, next_t0, 50), &facts(next_t0, 50), Some(&second)),
            Err(EpisodeError::ChunkIndexNotIncreasing { previous: 1, got: 1 })
        );
        assert_eq!(
            verify(&env, &at(0, next_t0, 50), &facts(next_t0, 50), Some(&second)),
            Err(EpisodeError::ChunkIndexNotIncreasing { previous: 1, got: 0 })
        );
        assert_eq!(verify(&env, &at(2, t0, 50), &facts(t0, 50), Some(&second)), Err(EpisodeError::Late));
        let just_before = rat(2_900_000_000, 3); // m = 29, two periods earlier.
        assert_eq!(
            verify(&env, &at(2, just_before, 50), &facts(just_before, 50), Some(&second)),
            Err(EpisodeError::Late)
        );
        assert_eq!(
            verify(&env, &at(5, next_t0, 50), &facts(next_t0, 50), Some(&second)),
            Err(EpisodeError::RepeatedT0),
            "a later index needs a strictly larger k, so an equal t0 is refused"
        );
        let next2 = rat(3_200_000_000, 3); // m = 32.
        let third = verify(&env, &at(5, next2, 50), &facts(next2, 50), Some(&second)).unwrap();
        assert_eq!((third.chunk_index(), third.t0()), (5, next2), "a strictly larger t0 with a larger index");
        let other_state = verify(&other, &foreign, &facts(t0, 50), None).unwrap();
        assert_eq!(
            verify(&env, &at(9, next_t0, 50), &facts(next_t0, 50), Some(&other_state)),
            Err(EpisodeError::ForeignPrevious)
        );
        let e2 = EpisodeEnvelopeV2::try_new(2, env.dt(), period, 0, TEST_NONCE).unwrap();
        let e2_state = verify(&e2, &ChunkBinding::for_envelope(&e2, 0, t0, 5, [7; 32]), &facts(t0, 5), None).unwrap();
        assert_eq!(e2_state.epoch(), 2);
        assert_eq!(
            verify(&env, &at(9, next_t0, 50), &facts(next_t0, 50), Some(&e2_state)),
            Err(EpisodeError::ForeignPrevious)
        );
        // Several faults at once report the first check in the documented order.
        let mut bad = ChunkBinding::for_envelope(&other, 0, half, 0, [7; 32]);
        bad.epoch = 9;
        assert_eq!(verify(&env, &bad, &facts(t0, 3), Some(&second)), Err(EpisodeError::EnvelopeHashMismatch));
    }

    #[test]
    fn integer_overflow_is_refused_and_extreme_values_do_not_wrap() {
        let g = GOLDEN_V2_20MS;
        assert_eq!(
            EpisodeEnvelopeV2::from_text(&g.replace("origin_ns 0\n", "origin_ns 18446744073709551616\n")),
            Err(EpisodeError::Overflow)
        );
        assert_eq!(
            EpisodeEnvelopeV2::from_text(&g.replace("dt_num_ns 2000000\n", "dt_num_ns 99999999999999999999\n")),
            Err(EpisodeError::Overflow)
        );
        assert_eq!(
            super::steps_per_action(rat(u64::MAX, 1), rat(1, u64::MAX)),
            Err(EpisodeError::Overflow)
        );
        assert_eq!(
            EpisodeEnvelopeV2::try_new(0, rat(1, u64::MAX), rat(u64::MAX, 1), 0, TEST_NONCE),
            Err(EpisodeError::Overflow)
        );
        let max = rat(u64::MAX, 1);
        let env = EpisodeEnvelopeV2::try_new(u64::MAX, max, max, u64::MAX, [0xff; 32]).unwrap();
        assert_eq!(EpisodeEnvelopeV2::from_text(&env.to_text()), Ok(env));
        let facts = |t0| ChunkFacts { t0, period: max, n_action_steps: 50 };
        let at = |t0| ChunkBinding::for_envelope(&env, u64::MAX, t0, 50, [0xff; 32]);
        assert!(super::verify_chunk_binding(&env, &at(max), &facts(max), None).is_ok());
        let tiny = rat(u64::MAX - 1, u64::MAX);
        assert_eq!(super::verify_chunk_binding(&env, &at(tiny), &facts(tiny), None), Err(EpisodeError::BeforeOrigin));
        assert_eq!(super::require_on_grid(u64::MAX, rat(1, u64::MAX), rat(u64::MAX, 1)), Ok(()));
        assert_eq!(ChunkBinding::from_text(&at(max).to_text()), Ok(at(max)));
    }

    /// The grid identity of Ferric `smolvla-ferromotion-v3` (interop section): `t0` is on the
    /// grid iff some `k >= 0` has `t0_num * pden == (origin * pden + k * pnum) * t0_den`.
    #[test]
    fn the_grid_is_ferric_v3s_identity_in_checked_u128() {
        let grid = super::require_on_grid;
        let p30 = rat(100_000_000, 3);
        // k = 0: t0 is the origin itself, as an integer and as a rational with den 1.
        assert_eq!(grid(0, p30, rat(0, 1)), Ok(()));
        assert_eq!(grid(7, p30, rat(7, 1)), Ok(()));
        // Non-trivial rationals on the 100000000/3 grid from origin 0 and from origin 5.
        assert_eq!(grid(0, p30, rat(700_000_000, 3)), Ok(()), "k = 7");
        assert_eq!(grid(0, p30, rat(100_000_000, 1)), Ok(()), "k = 3 is an integer t0");
        assert_eq!(grid(5, p30, rat(100_000_015, 3)), Ok(()), "k = 1 from origin 5");
        assert_eq!(grid(5, p30, rat(500_000_015, 3)), Ok(()), "k = 5 from origin 5");
        // Off grid, at and after the origin.
        assert_eq!(grid(0, p30, rat(50_000_000, 3)), Err(EpisodeError::OffGrid), "k = 1/2");
        assert_eq!(grid(0, p30, rat(100_000_001, 3)), Err(EpisodeError::OffGrid));
        assert_eq!(grid(5, p30, rat(100_000_000, 3)), Err(EpisodeError::OffGrid), "origin not added");
        // Before the origin: no k >= 0 exists, including a t0 one period before it.
        assert_eq!(grid(5, p30, rat(4, 1)), Err(EpisodeError::BeforeOrigin));
        assert_eq!(grid(100_000_000, p30, rat(200_000_000, 3)), Err(EpisodeError::BeforeOrigin), "k = -1");
        assert_eq!(grid(1, p30, rat(0, 1)), Err(EpisodeError::BeforeOrigin));
        // Overflow of origin * period_den * t0_den is refused, not rewritten into a smaller form.
        assert_eq!(grid(u64::MAX, p30, rat(1, u64::MAX)), Err(EpisodeError::Overflow));
        assert_eq!(grid(u64::MAX, rat(u64::MAX, 2), rat(u64::MAX, 1)), Ok(()), "MAX * 2 * 1 fits u128, k = 0");
        let env = EpisodeEnvelopeV2::try_new(1, rat(5_000_000, 3), p30, u64::MAX, TEST_NONCE).unwrap();
        let t0 = rat(1, u64::MAX);
        let binding = ChunkBinding::for_envelope(&env, 0, t0, 5, [7; 32]);
        let facts = ChunkFacts { t0, period: p30, n_action_steps: 5 };
        assert_eq!(super::verify_chunk_binding(&env, &binding, &facts, None), Err(EpisodeError::Overflow));
        // Exhaustive agreement with the identity itself, searched over k, on small reduced values.
        let mut on = 0usize;
        for origin in 0..6u64 {
            for (pn, pd) in [(1u64, 1u64), (2, 1), (3, 2), (5, 3), (7, 4)] {
                for t0n in 0..40u64 {
                    for t0d in 1..6u64 {
                        let Ok(t0) = NsRational::try_new(t0n, t0d) else { continue };
                        let lhs = u128::from(t0n) * u128::from(pd);
                        let exists = (0..200u128).any(|k| {
                            lhs == (u128::from(origin) * u128::from(pd) + k * u128::from(pn)) * u128::from(t0d)
                        });
                        let got = grid(origin, rat(pn, pd), t0);
                        assert_eq!(got.is_ok(), exists, "origin {origin} period {pn}/{pd} t0 {t0n}/{t0d}");
                        if !exists {
                            let before = lhs < u128::from(origin) * u128::from(pd) * u128::from(t0d);
                            let want = if before { EpisodeError::BeforeOrigin } else { EpisodeError::OffGrid };
                            assert_eq!(got, Err(want));
                        }
                        on += usize::from(exists);
                    }
                }
            }
        }
        assert!(on > 100, "{on} on-grid cases exercised");
    }

    /// Binding 1's four rational fields are `u64` decimal text: `u64::MAX` parses, `u64::MAX + 1`
    /// is refused, and so are a sign and a leading zero.
    #[test]
    fn binding_rational_fields_are_canonical_u64_decimal() {
        let g = GOLDEN_BINDING_FULL;
        let max = "18446744073709551615";
        let over = "18446744073709551616";
        let cases = [
            ("t0_num_ns 1000000000\nt0_den 1\n", format!("t0_num_ns {max}\nt0_den 1\n")),
            ("t0_num_ns 1000000000\nt0_den 1\n", format!("t0_num_ns 1\nt0_den {max}\n")),
            ("period_num_ns 20000000\nperiod_den 1\n", format!("period_num_ns {max}\nperiod_den 1\n")),
            ("period_num_ns 20000000\nperiod_den 1\n", format!("period_num_ns 1\nperiod_den {max}\n")),
        ];
        for (old, new) in &cases {
            let text = g.replace(old, new);
            assert_ne!(text, g);
            let parsed = ChunkBinding::from_text(&text).unwrap_or_else(|e| panic!("{new:?}: {e}"));
            assert_eq!(parsed.to_text(), text, "u64::MAX round-trips");
            let too_wide = text.replace(max, over);
            assert_eq!(ChunkBinding::from_text(&too_wide), Err(EpisodeError::Overflow), "{new:?} + 1");
        }
        for key in ["t0_num_ns 1000000000", "t0_den 1", "period_num_ns 20000000", "period_den 1"] {
            let (name, value) = key.split_once(' ').unwrap();
            for bad in [format!("0{value}"), format!("+{value}"), format!("-{value}"), format!(" {value}")] {
                let text = g.replace(&format!("{key}\n"), &format!("{name} {bad}\n"));
                assert_ne!(text, g);
                assert!(ChunkBinding::from_text(&text).is_err(), "{name} {bad:?} is refused");
            }
            let zeros = g.replace(&format!("{key}\n"), &format!("{name} 00\n"));
            assert!(ChunkBinding::from_text(&zeros).is_err(), "{name} 00");
        }
        assert_eq!(
            ChunkBinding::from_text(&g.replace("t0_den 1\n", "t0_den 01\n")),
            Err(EpisodeError::BadDecimal)
        );
        assert_eq!(
            ChunkBinding::from_text(&g.replace("period_den 1\n", "period_den +1\n")),
            Err(EpisodeError::BadDecimal)
        );
    }

    /// Fixed seed. Random reduced clocks and on-grid bindings round-trip byte for byte, verify,
    /// and every single-byte edit of their text is either refused or is itself canonical.
    #[test]
    fn randomized_records_round_trip_and_every_accepted_edit_is_canonical() {
        let mut rng = crate::rng::Rng::new(0x5eed_0001);
        let alphabet = b"0123456789abcdefABCDEF +-\n\rxz_";
        let mut accepted_edits = 0usize;
        let mut refused_edits = 0usize;
        let mut built = 0usize;
        for _ in 0..3_000 {
            let dn = 1 + next_u64(&mut rng) % (1 << 40);
            let dd = 1 + next_u64(&mut rng) % (1 << 20);
            let g = super::gcd(dn, dd);
            let dt = rat(dn / g, dd / g);
            let k = 1 + next_u64(&mut rng) % 1_000;
            let (pn, pd) = (dt.num_ns() * k, dt.den());
            let g = super::gcd(pn, pd);
            let period = rat(pn / g, pd / g);
            let origin = next_u64(&mut rng) >> (next_u64(&mut rng) % 64);
            let mut nonce = [0u8; 32];
            for b in &mut nonce {
                *b = rng.next_u32() as u8;
            }
            let env = EpisodeEnvelopeV2::try_new(next_u64(&mut rng), dt, period, origin, nonce).unwrap();
            assert_eq!(env.steps_per_action(), k);
            assert_eq!(env.dt_bits(), super::rne_f64_seconds(dt.num_ns(), dt.den()).unwrap());
            let text = env.to_text();
            let back = EpisodeEnvelopeV2::from_text(&text).unwrap();
            assert_eq!((back, back.to_text()), (env, text.clone()));
            let m = u128::from(next_u64(&mut rng) % 10_000);
            let t0_num = u128::from(origin) * u128::from(period.den()) + m * u128::from(period.num_ns());
            let Ok(t0_num) = u64::try_from(t0_num) else { continue };
            let g = super::gcd(t0_num, period.den());
            let t0 = rat(t0_num / g, period.den() / g);
            let n = 1 + rng.next_u32() % 50;
            let mut chunk = [0u8; 32];
            for b in &mut chunk {
                *b = rng.next_u32() as u8;
            }
            let binding = ChunkBinding::for_envelope(&env, next_u64(&mut rng), t0, n, chunk);
            let facts = ChunkFacts { t0, period, n_action_steps: n };
            assert!(super::verify_chunk_binding(&env, &binding, &facts, None).is_ok(), "{binding:?}");
            let btext = binding.to_text();
            assert_eq!(ChunkBinding::from_text(&btext).map(|b| b.to_text()), Ok(btext.clone()));
            built += 1;
            for source in [&text, &btext] {
                let mut bytes = source.clone().into_bytes();
                let i = rng.below(bytes.len() as u32) as usize;
                bytes[i] = alphabet[rng.below(alphabet.len() as u32) as usize];
                let edited = String::from_utf8(bytes).unwrap();
                let (env_ok, bind_ok) = (EpisodeEnvelopeV2::from_text(&edited), ChunkBinding::from_text(&edited));
                match (env_ok, bind_ok) {
                    (Ok(e), _) => {
                        assert_eq!(e.to_text(), edited);
                        accepted_edits += 1;
                    }
                    (_, Ok(b)) => {
                        assert_eq!(b.to_text(), edited);
                        accepted_edits += 1;
                    }
                    _ => refused_edits += 1,
                }
            }
        }
        assert!(built > 2_000, "{built}");
        assert!(accepted_edits > 0 && refused_edits > accepted_edits, "{accepted_edits} {refused_edits}");
    }
}

#[cfg(test)]
mod full_state_tests {
    use super::{FULL_STATE_MAGIC, FullStateError, Mode, NeuronState, Sim, SimError, TimebaseError};
    use crate::net::{Net, NetBuilder};

    const PERIOD_NS: u64 = 100_000;

    fn net6() -> Net {
        let mut b = NetBuilder::new(6);
        for &(pre, post, w, d) in &[
            (0, 1, 2.0e-3, 0),
            (1, 2, 1.5e-3, 1),
            (2, 3, 2.5e-3, 3),
            (3, 0, -1.0e-3, 2),
            (4, 5, 2.0e-3, 0),
            (5, 4, 1.0e-3, 1),
            (0, 5, 3.0e-3, 2),
            (2, 4, -0.5e-3, 0),
            (5, 0, 0.0, 3),
        ] {
            b.connect(pre, post, w, d).unwrap();
        }
        b.build()
    }

    /// Uneven drive so the neurons do not move in lockstep and the ring is busy.
    fn drive(base: f64, tick: u64) -> Vec<f64> {
        (0..6u64)
            .map(|k| {
                if k == 5 || (tick + k).is_multiple_of(5) {
                    0.0
                } else {
                    base * (1.0 + 0.25 * k as f64)
                }
            })
            .collect()
    }

    fn build<N: NeuronState + Copy + core::fmt::Debug>(proto: N, mode: Mode, exact: bool, episode: bool) -> Sim<N> {
        let dt = super::nominal_seconds(PERIOD_NS).unwrap();
        let mut sim = Sim::new(net6(), vec![proto; 6], dt, mode).unwrap();
        if exact {
            sim = sim.with_exact_timing().unwrap();
        }
        if episode {
            sim.episode_start(7_000, PERIOD_NS).unwrap();
        }
        sim
    }

    /// Run `before` ticks, export, restore into a fresh `Sim`, then run `after` more ticks on both
    /// and require the same spikes and the same full-state bytes at every tick.
    fn continues_bit_for_bit<N: NeuronState + Copy + core::fmt::Debug>(proto: N, base: f64, mode: Mode, exact: bool) -> usize {
        let (before, after) = (137u64, 263u64);
        let mut whole = build(proto, mode, exact, true);
        let mut spikes = 0;
        for tick in 0..before {
            spikes += whole.step(&drive(base, tick)).len();
        }
        let bytes = whole.full_state_bytes();
        let mut restored = Sim::<N>::from_full_state(&bytes).expect("own export restores");
        assert_eq!(restored.full_state_bytes(), bytes, "{}: restore then export is the identity", N::STATE_MODEL);
        assert_eq!(restored.state_bytes(), whole.state_bytes());
        for tick in before..before + after {
            let ext = drive(base, tick);
            let a = whole.step(&ext);
            let b = restored.step(&ext);
            assert_eq!(a, b, "{} {mode:?} exact={exact}: spikes differ at tick {tick}", N::STATE_MODEL);
            assert_eq!(
                restored.full_state_bytes(),
                whole.full_state_bytes(),
                "{} {mode:?} exact={exact}: state differs at tick {tick}",
                N::STATE_MODEL
            );
            spikes += a.len();
        }
        // The uninterrupted run is itself reproducible from scratch.
        let mut fresh = build(proto, mode, exact, true);
        for tick in 0..before + after {
            fresh.step(&drive(base, tick));
        }
        assert_eq!(fresh.full_state_bytes(), whole.full_state_bytes());
        assert!(spikes > 0, "{} {mode:?} exact={exact}: the run must spike to test anything", N::STATE_MODEL);
        spikes
    }

    fn every_mode<N: NeuronState + Copy + core::fmt::Debug>(proto: N, base: f64) {
        let mut runs = vec![(Mode::Clocked, false)];
        if N::EXACT_OVER_GAPS {
            runs.push((Mode::EventDriven, false));
        }
        if N::EXACT_TIMING {
            runs.push((Mode::Clocked, true));
            if N::EXACT_OVER_GAPS {
                runs.push((Mode::EventDriven, true));
            }
        }
        for (mode, exact) in runs {
            continues_bit_for_bit(proto, base, mode, exact);
        }
        let mut record = Vec::new();
        proto.put_state(&mut record);
        assert_eq!(record.len(), N::STATE_LEN, "{}", N::STATE_MODEL);
        let mut again = Vec::new();
        N::take_state(&record).unwrap().put_state(&mut again);
        assert_eq!(again, record, "{}", N::STATE_MODEL);
        assert!(N::take_state(&record[..record.len() - 1]).is_err());
        record.push(0);
        assert_eq!(N::take_state(&record).err(), Some(FullStateError::TrailingBytes));
    }

    #[test]
    fn every_neuron_model_continues_bit_for_bit_after_a_restore() {
        use crate::convert::{Reset, SpikingRelu};
        use crate::exponential::{AdEx, Eif, Qif, Theta};
        use crate::hh::{HodgkinHuxley, ReducedHh};
        use crate::neuron::{AdaptiveLif, IntegrateAndFire, Izhikevich, Lif};
        every_mode(Lif::default(), 2e-8);
        every_mode(IntegrateAndFire::default(), 6e-9);
        every_mode(AdaptiveLif::new(Lif::default(), 0.1, 2e-3), 2e-8);
        every_mode(Izhikevich::regular_spiking(), 6e-8);
        every_mode(HodgkinHuxley::default(), 2e-9);
        every_mode(ReducedHh::default(), 2e-9);
        every_mode(SpikingRelu::new(1e-9, 1.0, Reset::BySubtraction), 2e-7);
        every_mode(SpikingRelu::new(1e-9, 1.0, Reset::ToZero), 2e-7);
        every_mode(Qif::default(), 2e-8);
        every_mode(Theta::default(), 6e-8);
        every_mode(Eif::default(), 2e-9);
        every_mode(AdEx::default(), 2e-9);
        let models = [
            Lif::STATE_MODEL,
            IntegrateAndFire::STATE_MODEL,
            AdaptiveLif::STATE_MODEL,
            Izhikevich::STATE_MODEL,
            HodgkinHuxley::STATE_MODEL,
            ReducedHh::STATE_MODEL,
            SpikingRelu::STATE_MODEL,
            Qif::STATE_MODEL,
            Theta::STATE_MODEL,
            Eif::STATE_MODEL,
            AdEx::STATE_MODEL,
        ];
        let mut unique = models.to_vec();
        unique.sort_unstable();
        unique.dedup();
        assert_eq!(unique.len(), models.len(), "model tags are distinct");
    }

    fn lif_sim(steps: u64, episode: bool) -> Sim<crate::neuron::Lif> {
        let mut sim = build(crate::neuron::Lif::default(), Mode::Clocked, false, episode);
        for tick in 0..steps {
            sim.step(&drive(2e-8, tick));
        }
        sim
    }

    fn reseal(mut body: Vec<u8>) -> Vec<u8> {
        let digest = crate::reservoir::sha256(&body);
        body.extend_from_slice(&digest);
        body
    }

    /// Byte offset of `state_bytes` inside the full state of a model with tag `tag`.
    fn core_at(tag: &str) -> usize {
        FULL_STATE_MAGIC.len() + 4 + 4 + tag.len() + 8
    }

    #[test]
    fn the_full_state_golden_is_pinned_and_state_bytes_kept_its_meaning() {
        use crate::neuron::Lif;
        const FIXTURE: &[u8] = include_bytes!("../tools/fixtures/full-state-v1-lif50.bin");
        const CORE_FIXTURE: &[u8] = include_bytes!("../tools/fixtures/full-state-v1-lif50-state-bytes.bin");
        const MANIFEST: &str = include_str!("../tools/fixtures/full-state-v1-lif50.sha256");
        let sim = lif_sim(50, true);
        let bytes = sim.full_state_bytes();
        let core = sim.state_bytes();
        let at = core_at(Lif::STATE_MODEL);
        assert_eq!(&bytes[at..at + core.len()], &core[..], "state_bytes is embedded unchanged");
        assert_eq!(bytes.as_slice(), FIXTURE, "generated bytes equal the fixture file");
        assert_eq!(core.as_slice(), CORE_FIXTURE, "embedded slice equals the state_bytes fixture");
        assert_eq!(&FIXTURE[at..at + CORE_FIXTURE.len()], CORE_FIXTURE);
        assert_eq!(bytes.len(), 970);
        assert_eq!(
            super::hex_lower(&crate::reservoir::sha256(&bytes)),
            "7d9bc9c1400bd2b14d4d5336bb713b91733353b9e0a17fa6b1852ecbb05617f1"
        );
        assert_eq!(
            super::hex_lower(&crate::reservoir::sha256(&core)),
            "01e52c73cf8376050d5b95581a6a8e15389668ad2f067d6e517b7d94fc753f13"
        );
        fn manifest(name: &str) -> &str {
            MANIFEST
                .lines()
                .find_map(|l| l.strip_suffix(name).and_then(|h| h.strip_suffix("  ")))
                .unwrap()
        }
        assert_eq!(
            super::hex_lower(&crate::reservoir::sha256(FIXTURE)),
            manifest("full-state-v1-lif50.bin")
        );
        assert_eq!(
            super::hex_lower(&crate::reservoir::sha256(CORE_FIXTURE)),
            manifest("full-state-v1-lif50-state-bytes.bin")
        );
        assert_eq!(Sim::<Lif>::from_full_state(&bytes).unwrap().full_state_bytes(), bytes);
        assert_eq!(Sim::<Lif>::from_full_state(FIXTURE).unwrap().full_state_bytes(), FIXTURE);
    }

    #[test]
    fn truncated_corrupted_and_wrong_version_input_is_refused() {
        use crate::neuron::{Izhikevich, Lif};
        let bytes = lif_sim(40, true).full_state_bytes();
        assert!(Sim::<Lif>::from_full_state(&bytes).is_ok());
        for k in 0..bytes.len() {
            assert!(Sim::<Lif>::from_full_state(&bytes[..k]).is_err(), "prefix of {k} bytes");
        }
        assert_eq!(Sim::<Lif>::from_full_state(&[]).err(), Some(FullStateError::Truncated));
        assert_eq!(Sim::<Lif>::from_full_state(&bytes[..10]).err(), Some(FullStateError::Truncated));
        assert_eq!(Sim::<Lif>::from_full_state(&bytes[..bytes.len() - 1]).err(), Some(FullStateError::ChecksumMismatch));
        for k in 0..bytes.len() {
            let mut bad = bytes.clone();
            bad[k] ^= 0x01;
            let got = Sim::<Lif>::from_full_state(&bad);
            assert!(got.is_err(), "flipped byte {k}");
        }
        let mut extra = bytes.clone();
        extra.push(0);
        assert_eq!(Sim::<Lif>::from_full_state(&extra).err(), Some(FullStateError::ChecksumMismatch));
        let mut bad = bytes.clone();
        bad[0] = b'F';
        assert_eq!(Sim::<Lif>::from_full_state(&bad).err(), Some(FullStateError::BadMagic));

        let body = bytes[..bytes.len() - 32].to_vec();
        let v = FULL_STATE_MAGIC.len();
        for version in [0u32, 2, u32::MAX] {
            let mut b = body.clone();
            b[v..v + 4].copy_from_slice(&version.to_le_bytes());
            assert_eq!(Sim::<Lif>::from_full_state(&reseal(b)).err(), Some(FullStateError::UnknownVersion { got: version }));
        }
        assert_eq!(Sim::<Izhikevich>::from_full_state(&bytes).err(), Some(FullStateError::WrongModel));

        let mut b = body.clone();
        b.push(0);
        assert_eq!(Sim::<Lif>::from_full_state(&reseal(b)).err(), Some(FullStateError::TrailingBytes));

        let core = core_at(Lif::STATE_MODEL);
        let mut b = body.clone();
        b[core + 8] = 2;
        assert_eq!(Sim::<Lif>::from_full_state(&reseal(b)).err(), Some(FullStateError::BadValue), "mode byte");

        // The record length is the 4 bytes before the neuron records.
        let records = body.len() - 6 * <Lif as NeuronState>::STATE_LEN;
        let mut b = body.clone();
        b[records - 4..records].copy_from_slice(&63u32.to_le_bytes());
        assert_eq!(
            Sim::<Lif>::from_full_state(&reseal(b)).err(),
            Some(FullStateError::WrongStateLength { got: 63, want: 64 })
        );
    }

    #[test]
    fn a_resealed_but_inconsistent_state_is_refused_by_name() {
        use crate::hh::HodgkinHuxley;
        use crate::neuron::{Izhikevich, Lif};
        // A postsynaptic index past the net, in the net.
        let sim = lif_sim(0, false);
        let body = |s: &Sim<Lif>| {
            let b = s.full_state_bytes();
            b[..b.len() - 32].to_vec()
        };
        let mut s = sim.clone();
        s.net.post[0] = 6;
        assert_eq!(Sim::<Lif>::from_full_state(&reseal(body(&s))).err(), Some(FullStateError::InvalidNet));
        let mut s = sim.clone();
        s.net.offset[3] = s.net.offset[4] + 1;
        assert_eq!(Sim::<Lif>::from_full_state(&reseal(body(&s))).err(), Some(FullStateError::InvalidNet));
        let mut s = sim.clone();
        s.net.delay[0] = s.net.max_delay + 1;
        assert_eq!(Sim::<Lif>::from_full_state(&reseal(body(&s))).err(), Some(FullStateError::InvalidNet));
        // A ring sized for another net.
        let mut s = sim.clone();
        s.net.max_delay += 1;
        assert_eq!(Sim::<Lif>::from_full_state(&reseal(body(&s))).err(), Some(FullStateError::InvalidRing));
        // An inject vector of the wrong length.
        let mut s = sim.clone();
        s.inject.push(0.0);
        assert_eq!(Sim::<Lif>::from_full_state(&reseal(body(&s))).err(), Some(FullStateError::InvalidRing));
        // A clock with an origin and no period.
        let mut s = sim.clone();
        s.origin_ns = Some(0);
        assert!(matches!(
            Sim::<Lif>::from_full_state(&s.full_state_bytes()).err(),
            Some(FullStateError::Clock(TimebaseError::DtPeriodMismatch { .. }))
        ));
        // Exact timing on a model without it, and event-driven on a model that cannot jump gaps.
        let izh = Sim::new(net6(), vec![Izhikevich::regular_spiking(); 6], 1e-4, Mode::Clocked).unwrap();
        let mut b = body_of(&izh);
        let core = core_at(Izhikevich::STATE_MODEL);
        b[core + 8 + 1 + 8 + 8 + 1 + 1] = 1;
        assert_eq!(Sim::<Izhikevich>::from_full_state(&reseal(b)).err(), Some(FullStateError::Sim(SimError::NoExactTiming)));
        let mut b = body_of(&izh);
        b[core + 8] = 1;
        assert_eq!(Sim::<Izhikevich>::from_full_state(&reseal(b)).err(), Some(FullStateError::Sim(SimError::NotExactOverGaps)));
        // A bool field outside 0 and 1: `armed` is the last byte of a Hodgkin-Huxley record.
        let hh = Sim::new(net6(), vec![HodgkinHuxley::default(); 6], 1e-4, Mode::Clocked).unwrap();
        let mut b = body_of(&hh);
        let last = b.len() - 1;
        b[last] = 2;
        assert_eq!(Sim::<HodgkinHuxley>::from_full_state(&reseal(b)).err(), Some(FullStateError::BadValue));
    }

    fn body_of<N: NeuronState + Copy + core::fmt::Debug>(sim: &Sim<N>) -> Vec<u8> {
        let b = sim.full_state_bytes();
        b[..b.len() - 32].to_vec()
    }
}
