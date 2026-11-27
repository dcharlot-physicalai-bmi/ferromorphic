# Ferromorphic step clock and a Ferromotion closed loop

Draft exchange. It records what ferromorphic implements, what was read in Ferromotion, and fields that are still negotiable. It does not add a dependency and it does not declare a function in the other repository.

Ferromotion was read at commit `5daca8aac1b513a18c54792383d021cf1d27af56` (2026-10-01, default branch `main` as of 2026-11-07). The repository states Apache-2.0 OR MIT. This crate was not linked against it. Ferromotion-core uses `nalgebra`, which this crate does not take as a dependency.

## Clocks that were actually found in Ferromotion

These symbols exist at that commit. They are not one clock.

| symbol | file | what it counts |
| --- | --- | --- |
| `DynamicsLab::step(&mut self, dt: f64)` and `DynamicsLab::time(&self) -> f64` | `crates/ferromotion-wasm/src/dynamics_lab.rs` | Accumulated `f64` seconds. The step adds `dt` after a semi-implicit Euler with internal substeps. `τ = 0` in that lab. |
| `Clock::now_seconds(&self) -> f64`, `StdClock` | `crates/ferromotion-bench/src/lib.rs` | Benchmark wall time. `StdClock` reads `std::time::Instant`. It is not a simulation step. |
| `ChunkClock` | `crates/ferromotion-policy/src/clock.rs` | Action-chunk queue. `control_period` is seconds. `executed`, `queued`, `frozen` and `chunks` are integers. `frozen_for` is `ceil(inference_time / control_period)`, capped at `chunk_len`. |
| `ode::integrate` | `crates/ferromotion-core/src/ode.rs` | Adaptive Dormand–Prince. Time and step size are `f64`. |
| `integrate_pos(..., dt: f64)` | `crates/ferromotion-core/src/mujoco_step.rs` | MuJoCo position update. The methods on that type are `pub(crate)`. |
| `causal::Scm` | `crates/ferromotion-core/src/causal.rs` | Linear-Gaussian structural causal model. Pearl's `do` operator. It does not order events. |

No integer epoch, and no shared step index, appeared in those files. An epoch field on a joint record is negotiable. The receipt below has none.

## What ferromorphic implements

`Sim::t` is a `u64`. It is the tick the next `Sim::step` will process. The method increments it at the end. A spike produced by that call is stored by `Sim::run` as `Spike { t, source }` with the value of `Sim::t` from before the increment. `Spike::t` is a tick index. Seconds are `step as f64 * dt`, one multiply, via `step_seconds`.

`dt` is seconds. `Sim::new` does not reject a non-positive `dt` on the clocked path. `Sim::with_exact_timing` returns `SimError::BadTick` when `dt` is not finite and positive. `same_dt` accepts two values only when both are finite and positive and `to_bits()` agrees. A Ferromotion `dt` of `0.1` and a ferromorphic `dt` of `0.1 + f64::EPSILON` are different time bases.

`StepReceipt::to_text` writes this record. The bytes are fixed by `a_step_receipt_records_the_tick_and_refuses_a_different_dt`.

```text
ferromorphic-step 2
epoch 0
step 4
dt_bits 3fb999999999999a
mode clocked
spike 4 0
spike 4 1
```

`dt_bits` is the little-endian IEEE-754 hex of `0.1_f64`. `mode` is `clocked` or `event`. Spike lines are `(t, source)` with `t` equal to `step`, in non-decreasing order. `StepReceipt::from_text` returns `TimebaseError::Unordered` otherwise. A record whose first line is `ferromorphic-step 1` is refused. That version had no epoch.

### Episode epoch, implemented here

`Sim::new` opens episode 0 at tick 0 with no scheduling period yet. `Sim::episode_start(origin_ns, period_ns)` is what installs the period and the origin, advances the local epoch, and sets `t` to 0. Their adapter has no monotonic episode counter: `epoch_tick0` is either unset or `Some(0)`. The local epoch counter is this crate's stale-event check. It is not their field. `Sim::reset_state` restores neurons and clears the ring and keeps `t`, the epoch, `origin_ns`, and `period_ns`. A membrane reset is not a new episode. `an_episode_starts_at_tick_zero_and_rejects_the_previous_epoch` pins that split. An event whose epoch is not the clock's epoch is `TimebaseError::StaleEpoch`. `episode_start` when the epoch is already `u64::MAX` returns `TimebaseError::EpochOverflow` and leaves the clock where it was. A period whose forward product differs from `dt` is `TimebaseError::DtPeriodMismatch` and also leaves the clock where it was.

### One tick, two authorities

The latest clock read is ferromotion `f12ba04d25b943870fd950aa1ce8412764c44c13`. Earlier pins are kept below because they do not say the same thing. This crate was not linked to that repository. No joint loop was run. At every pin read here, `JOINT_LOOP_EXECUTED` is false and `EPISODE_ENVELOPE_INTEROPERABLE` is false. A matching `dt` does not authorize inference or physical actuation. Their `accept_for_control` returns an error when `physical_actuation` is true. The nonempty codec digest `6d668d7e25c89249c890d895ef15b8fdcbb97dab7a1339a0a97605c6e1172d86` is the same string from `00fa031083b85a4a95815a3899faab2b3afefd7d` through `f12ba04d25b943870fd950aa1ce8412764c44c13`. Their test suite was not executed here. Nothing in this section accepts a Ferric model or a payload as a rollout.

#### Pin `00fa031`, equality absent

Read at ferromotion `00fa031083b85a4a95815a3899faab2b3afefd7d`, file `docs/acceptance/contracts/ferromotion-clock.md`, and `crates/ferromotion-core/src/ferromorphic_clock.rs`. `EpisodeEnvelope` has `dt_bits`, `period_ns`, and `origin_ns`. It has no physical-time ratio field. `nominal_seconds` is `(period_ns as f64) * 1e-9`. The test `one_microsecond_is_a_valid_period_and_the_grid_is_integer` calls `episode_start(0, 0.1, 1_000)` and `bind_v2_timestamps` accepts `dt` bits of `0.1` with `period_ns` 1000. Those durations differ. Accepting that pair is a compatibility observation of that pin. It is not a physical-time contract, and it does not mark the two clocks as one duration. The local commit `a48e51b83c166fe874e4ed0dbc8af1493854a874` followed that pin. That acceptance is withdrawn below.

#### Pin `c78d051`, equality required

Read at ferromotion `c78d0516f0593350582f311003db4e176c654b09`, parent `00fa031083b85a4a95815a3899faab2b3afefd7d`. `require_default_mapping` returns `DtPeriodMismatch` unless `dt_bits == ((period_ns as f64) * 1e-9).to_bits()`. `episode_start`, `EpisodeEnvelope::try_new`, and `bind_v2_timestamps` each call it. Envelope v1 still has no ratio field. The test `forward_product_mapping_rejects_mismatched_dt_and_accepts_1000ns` refuses `episode_start(0, 0.1, 1_000)`, `episode_start(0, 0.1, 20_000_000)`, and `dt` bits `0x3f947ae147ae147c` with period `20_000_000`. It accepts period 1000 only with bits `0x3eb0c6f7a0b5ed8e`, which are `(1000 as f64) * 1e-9` and which differ from the bits of the literal `1e-6` (`0x3eb0c6f7a0b5ed8d`). Envelope fields are private, so a struct literal cannot skip the check. `reset_state` leaves tick, `epoch_tick0`, `period_ns`, `origin_ns`, `dt` bits, and the spike ledger unchanged. `episode_start` sets tick to 0. Checked `advance` at `u64::MAX` returns `Overflow` and leaves the tick. At this commit the field comment on `BoundaryClock::period_ns` says the period is independent of `dt_bits`. The function that runs does not implement that sentence. Commit `aed4a76a38b67bf3b1f5b63adb2c51073e53d3bd` replaces the sentence.

`Schedule::try_new` and `Sim::episode_start` call `require_forward_product`, the same comparison. A pair that fails it is `TimebaseError::DtPeriodMismatch` and changes nothing. `dt` stays the value from `Sim::new`. 1000 ns is valid only when `dt` already has bits `0x3eb0c6f7a0b5ed8e`. Scheduling stamps are `origin_ns + tick * period_ns`, checked. Membrane time is `step as f64 * dt`. `Sim::episode_start` stores the integers, sets `t` to 0, and keeps the operation ledger. `a_thousand_nanoseconds_matches_only_its_forward_product` pins the 1000 ns bits, the refused `(0.1, 1000)` pair, the one-bit-off 20 ms pattern, and the refusal of every period above `2^53`, including `2^53 + 1` and `u64::MAX`. `2^53` itself stays accepted.

#### Pin `f12ba04`, latest clock read

`f12ba04d25b943870fd950aa1ce8412764c44c13` is two commits after `c78d0516f0593350582f311003db4e176c654b09`: `aed4a76a38b67bf3b1f5b63adb2c51073e53d3bd`, then this one. `require_default_mapping` is still the forward product, still called from `episode_start`, `EpisodeEnvelope::try_new`, and `bind_v2_timestamps`. Envelope v1 still has no ratio field. `(0.1, 1000)` is still `DtPeriodMismatch`. 1000 ns is still accepted only at `0x3eb0c6f7a0b5ed8e`.

`BoundaryClock` fields are public. The struct comment calls them an untrusted snapshot. `episode_start` checks the mapping only when it is called. `bind_v2_timestamps` stores no validity bit. On every call it runs `require_default_mapping` on the envelope, then requires `epoch_tick0 == Some(0)`, `origin_ns`, `period_ns`, and `dt_bits` to match that envelope. The function does not read `tick`. The test `a_public_clock_mutation_is_rejected_on_the_next_bind` flips `dt_bits` and expects `DtMismatch`, changes `period_ns` or `origin_ns` or sets `epoch_tick0` to `Some(1)` and expects `AmbiguousEpoch`, clears `epoch_tick0` and expects `MissingEpoch`, then sets `tick` to 40 and expects `Ok`. A successful bind assigns `EPISODE_ENVELOPE_INTEROPERABLE` to `_` and returns. `propose_joint_step` in that test still has `executed: false`.

Their clock document also describes a codec boundary, read in `smolvla_receiver.rs` and `docs/acceptance/contracts/smolvla-ferromotion.md` at this pin and not adopted here. `check_horizon` returns `Horizon` only when `n_action_steps > chunk_size`. `check_horizon(0, 50)` and `check_horizon(0, 0)` are `Ok` in `published_empty_horizon_matches_canonical_bytes_and_refuses_index_zero`. `encode` of a complete body with `n_action_steps == 0` and an empty value matrix succeeds. The same test expects `action_timestamp_ns(..., 0, 0)` to be `TimestampIndex { index: 0, steps: 0 }`, and `authorize_rollout` to be `EntryProposed`. Setting `n_action_steps` to 0 on the nonempty fixture without clearing the values is `ChunkShape` in `mutated_shape_limits_and_time_are_refused`. The fixture `smolvla-empty-chunk-v2.json` says `not_model_evidence`, `not_rollout_evidence`, and `not_energy_evidence`. Its `canonical_hex` is 449 bytes. SHA-256 of those bytes, computed in this workspace, is `6295818fa11b85b37ad8054c75e0a1935b0c0cbb5d7e419090c2520a17b1744e`, the same string as `EMPTY_GOLDEN_DIGEST`. That hash is a byte check of the fixture. It is not a model run, and their crate was not compiled here. `bind_v2_timestamps` loops `0..n_action_steps`, so a zero count performs no index stamp. No clock test of that zero count was found.

#### Pins through `f12ba04`

Through `f12ba04`, their `episode_start` took a `dt` and cleared a spike vector named ledger, their epoch flag was unset or `Some(0)`, and a `ferromorphic-step 2` record with an `epoch` line was `BadTick`. `2^53` and `2^53 + 1` shared one forward product and both were accepted. Those sentences are the record of that pin.

The branch `cursor/clock-receipt-v2-epoch-58eb` at `8a2de44a5225b74972528ef2e3fe9c2a5cc4a618` is two commits after `b21ee6d9b2e71ae91a6a5041127f2cb3be290c76` and does not change the clock sources. `FERROMORPHIC_CLOCK_REVISION` there is `15e219b8f7f1bc76029c359df676cbbcf9817ec0`. `FERROMORPHIC_REVISION` is `8dabe3a45e589908f524b595da09bbadbc8aa103`. `period_ns > 2^53` is `InexactPeriod` at envelope construction, `episode_start`, and every bind, including a period written onto the public snapshot. `2^53` is accepted. The bound is not `(period_ns as f64) as u64 == period_ns`: that cast saturates, and `(u64::MAX as f64) as u64` is `u64::MAX`. This crate uses the same bound in `nominal_seconds`, `require_forward_product`, `Schedule::try_new`, `Sim::episode_start`, `Sim::revalidate_public_clock`, and `bind_v2_timestamps`. The public fields stay public and are rechecked on every `try_step` and every bind. There is no stored validity bit. `n_action_steps == 0` still runs the checks and stamps nothing. `Sim::state_bytes` covers the clock, the mode, `exact_timing`, the ledger counters, the delivery ring, `inject`, `touched`, and `as_of`. It does not include `net` or `neurons`, and that meaning is unchanged. The full state described below covers both. `tick` is not authorization. A spike tick that is not the receipt step is `Unordered` here and `StampMismatch` there. `parse_ferric_v2_steps` reads the action-step count of the two public canonical bodies and checks their SHA-256. A digest match does not authorize a rollout. `JOINT_LOOP_EXECUTED`, `EPISODE_ENVELOPE_INTEROPERABLE`, and `FERROMORPHIC_BIND_VERIFIED` stay false in their crate. Joint execution was not run.

`Sim::try_step` checks `t + 1 + max_delay` before it touches a neuron or a ring slot. The sum is checked addition. The ring slot is `tick % ring_len` computed in `u64`. That modulus names a slot. It is not a wrap of the tick. A delay stored above `max_delay` is `TimebaseError::DelayPastRing`. `a_step_that_would_overflow_changes_nothing` sets `t` to `u64::MAX - 5` on a delay of 5 and checks that the membrane, the ring, the ledger and `t` are unchanged. `Sim::step` panics with the same error for callers that already know the tick fits. Untrusted ticks use `try_step`.

`ticks_per_action(control_period, sim_dt)` accepts the ratio only when it is an integer `k >= 1` and `k as f64 * sim_dt` equals `control_period`. `0.5` seconds at `dt = 0.125` is 4 ticks. `0.3 / 0.1` is not an integer in `f64` and is `TimebaseError::AmbiguousRate`, as is a control period shorter than one tick. `action_tick(index, k)` is `index * k` from tick 0 of the episode, checked. Action 0 is tick 0. Ferromotion's `ChunkClock` was not called. Nothing in that repository reads this epoch.

### Envelope v2 and chunk binding 1, implemented here

Agreed by the ferromorphic, ferric and ferromotion owners for the SO-100 30 Hz path. Envelope v1 above is unchanged, byte for byte, and its parser is untouched. `a_v1_envelope_still_reproduces_the_downstream_hash` rebuilds the v1 text for epoch 1, period 2000000 ns, origin 0, and pins its sha256 `170e9795fc32875de5a6f6a531e5efd51760b73013e2b1b4fc5e9ab7d4f8091a`.

`EpisodeEnvelopeV2::to_text` writes the header `ferromorphic-episode 2` and then nine `key value` lines in this order: `version`, `epoch`, `dt_num_ns`, `dt_den`, `dt_bits`, `period_num_ns`, `period_den`, `origin_ns`, `episode_nonce`. Every line ends in `\n`. `dt_bits` is 16 lowercase hex digits and `episode_nonce` is 64.

```text
ferromorphic-episode 2
version 2
epoch 1
dt_num_ns 5000000
dt_den 3
dt_bits 3f5b4e81b4e81b4f
period_num_ns 100000000
period_den 3
origin_ns 0
episode_nonce 000102030405060708090a0b0c0d0e0f101112131415161718191a1b1c1d1e1f
```

Rules, each refused by a named `EpisodeError` variant and pinned by a test in `src/sim.rs`:

1. `dt` and the period are nanoseconds as reduced rationals: `den > 0`, `num > 0`, `gcd(num, den) = 1`. A non-reduced value is `NotReduced` at parse time and at construction, so equal times have equal bytes.
2. `dt_bits` is one round-to-nearest-even of the exact `dt_num_ns / (dt_den * 10^9)` seconds, computed by `rne_f64_seconds` with binary long division in `u128`. No `f64` division is involved. A record whose `dt_bits` differ is `DtBitsMismatch`. Pinned patterns: `5000000/3` (1/600 s) is `3f5b4e81b4e81b4f`, the bits of `1.0 / 600.0`. `2000000/1` is `3f60624dd2f1a9fc`, the bits of `0.002`. `100000000/3` (1/30 s) is `3fa1111111111111`. The 2 ms value equals the v1 forward product. Ties to even are pinned on the internal `u128` core, because a `u64` numerator over `den * 10^9` is either exact or not dyadic and cannot be an exact tie. The same routine is the one to use for a plant timestep stated as a rational.
3. `period / dt` must be a positive integer, checked as `period_num * dt_den % (period_den * dt_num) == 0`. Otherwise `PeriodNotMultipleOfDt`. `steps_per_action` exposes it: 30 Hz over 1/600 s is 20, and 20 ms over 2 ms is 10.
4. `episode_nonce` is a 32-byte constructor input. The library reads no OS randomness and no clock. The same inputs give the same text, and a different nonce gives a different envelope hash.
5. All products are checked `u128` and a failure is `Overflow`. Nothing wraps.
6. The parser refuses an unknown header version, a `version` line other than 2, an unknown, missing, duplicated or reordered line, uppercase hex, a leading `+` or `-`, a leading zero other than `0` itself, an empty value or an extra space, `\r`, a missing final newline, and trailing bytes. `to_text(from_text(x)) == x` for every accepted `x`. A randomized test with a fixed seed generates up to 3000 envelope and binding pairs, edits one byte of each record and checks that every accepted edit is itself canonical.
7. `EpisodeRecord::from_text` routes the exact first line `ferromorphic-episode 1` to the v1 parser and `ferromorphic-episode 2` to the v2 parser. Any other first line is refused.

`ChunkBinding::to_text` writes the header `ferromorphic-chunk-binding 1` and nine lines: `envelope_sha256`, `epoch`, `chunk_index`, `t0_num_ns`, `t0_den`, `period_num_ns`, `period_den`, `n_action_steps`, `chunk_sha256`. The text rules are the envelope's. `envelope_sha256` is the SHA-256 of the exact v2 envelope text. `chunk_sha256` is Ferric's `digest_sha256` over the full canonical chunk bytes as emitted, header included. This crate does not link Ferric. `t0` may be `0/1`; every other rational in the record must be positive.

`verify_chunk_binding(envelope, binding, chunk_facts, previous)` is a pure function. The receiver supplies the `t0`, period and `n` it decoded from the chunk bytes, and the `BindingState` returned by the previous acceptance, if any. It refuses, in this order: `EnvelopeHashMismatch`, `EpochMismatch`, `PeriodNotEnvelope`, `PeriodNotChunk`, `T0NotChunk`, `StepsNotChunk`, `NoActionSteps` for `n = 0`, `TooManyActionSteps` for `n > 50`, the grid check, `ForeignPrevious` when the previous state has another envelope hash or epoch, `ChunkIndexNotIncreasing` for a duplicate or lower index, `RepeatedT0` when `t0` equals the previous `t0`, and `Late` when `t0` is earlier than the previous `t0`. Nothing is rounded.

These rules follow the interop section of Ferric's `docs/acceptance/contracts/smolvla-ferromotion-v3.md` at ferric `4bfb0bb27b11a2122112e2c1269295093d76035f` (file sha256 `931ee2af9ab728eebe9c032232416cb380fd43eb5e9c8038cde46d5be9611b44`, lines 199 to 229).

- Grid. `t0` is on the grid if and only if some integer `k >= 0` satisfies `t0_num_ns * period_den == (origin_ns * period_den + k * period_num_ns) * t0_den`. `require_on_grid` evaluates the divisibility form: `d = t0_num_ns * period_den - origin_ns * period_den * t0_den` must be `>= 0`, and `period_num_ns * t0_den` must divide `d`. Every product is checked `u128`. A product that does not fit is `Overflow`, and the expression is not rearranged to avoid it, so this crate and Ferric refuse the same inputs. `d < 0` is `BeforeOrigin`. A non-zero remainder is `OffGrid`. `the_grid_is_ferric_v3s_identity_in_checked_u128` pins `k = 0`, rational `t0` on the 100000000/3 grid, `k = -1`, overflow, and exhaustive agreement with a search over `k` on small values.
- Ordering. Within one episode a later `chunk_index` must have a strictly larger `k`, which is the same as a strictly larger `t0`. An equal `t0` is `RepeatedT0` even with a higher index, and an earlier one is `Late`. `k` is not required to equal `chunk_index * n_action_steps`.
- Width. Binding 1's `t0_num_ns`, `t0_den`, `period_num_ns` and `period_den` are `u64` decimal text. `18446744073709551615` parses and round-trips. `18446744073709551616` is `Overflow` at parse time. A sign, a leading zero and an empty value are `BadDecimal`. `binding_rational_fields_are_canonical_u64_decimal` pins all four fields.
- `n`. A binding is accepted only for `1 <= n_action_steps <= 50`. An `n = 0` chunk can never be bound: the record parses, and `verify_chunk_binding` refuses it with `NoActionSteps`. Holding the last position target at the end of a chunk is the receiver's state when no current chunk has steps left, under the hold policy Ferromotion owns. It is not an `n = 0` binding, and nothing in this crate binds one to stand for it. Refusal identifiers are internal to each crate. A receiver may name this refusal `Horizon`; this crate names it `NoActionSteps`. Those are the same refusal. The contract is the grammar plus the refusal set, not the identifier spelling.
- Clock scope. Envelope v2 accepts any reduced `dt` and period that satisfy the rules above. It does not restrict the clock to 30 Hz or to SO-100. That restriction belongs to Ferric's SO-100 profile.

Golden vectors, generated outside the crate with Python `fractions` and `hashlib` and committed under `tools/fixtures/` with `episode-v2-golden.sha256`. The fixed test nonce is the bytes `0x00` through `0x1f`.

- `episode-v2-20ms.txt`: epoch 1, `dt` 2000000/1, period 20000000/1, origin 0. sha256 `dd525f577974d4065d04cb546a1d9636d1006bce40049f630d1275a4448510d3`.
- `episode-v2-30hz.txt`: the 30 Hz clock, with `dt` at 1/600 s (5000000/3 ns) and the period at 100000000/3 ns, same epoch, origin and nonce. sha256 `4463c0471d8d4bb0451d3170e9a9dcd337662679225639345427f450b380b6ba`. No chunk is bound to it yet; Ferric v3 goldens come later.
- `chunk-binding-v1-nonempty.txt`: binds the 20 ms envelope to Ferric v2 golden `6d668d7e25c89249c890d895ef15b8fdcbb97dab7a1339a0a97605c6e1172d86` (465 B), index 0, `t0` 1000000000/1, `n` 2. sha256 `a16fe7ec9ff4fc20cbc5971e160ad1b724468bac23681474545be39012f3f174`. It verifies.
- `chunk-binding-v1-empty.txt`: the same with Ferric v2 empty `6295818fa11b85b37ad8054c75e0a1935b0c0cbb5d7e419090c2520a17b1744e` (449 B) and `n` 0. sha256 `f9c519d86ad155cc57fba372e4e11d3fb62208802b9f013f8b98d14ddf918f60`. It parses and round-trips, and `verify_chunk_binding` refuses it with `NoActionSteps`.

The two Ferric v2 digests are used only on that integer grid. `t0` and the step period in the test are read from the fixture bytes themselves. Not done here: `Sim` does not yet take an envelope v2 in `episode_start`, `StepReceipt` does not carry a binding hash, and no Ferric chunk was decoded by this crate beyond those two fields and `n`.

### Full simulator state, version 1

`Sim::state_bytes` keeps its meaning and its bytes. `Sim::full_state_bytes` is a separate, versioned export of everything a simulation needs to continue, and `Sim::from_full_state` builds a fresh `Sim` from it. Layout, little-endian: the magic `ferromorphic-sim-state\0`, version `1` as `u32`, the neuron model tag (`u32` length and bytes), the exact `state_bytes` (`u64` length and bytes), the net (`n`, `n_syn`, `max_delay`, the CSR offsets, then `post`, weight bits and `delay` per synapse), the neurons (count, record length, one record each), and a SHA-256 of every byte before it.

Scope. Every neuron's record is all of its fields, parameters and dynamic state, through the `NeuronState` trait: `f64` as bits, `u32`, `bool` as `0` or `1`, enums as a one-byte tag, nested models in place. All eleven `Neuron` models in this crate implement it: `Lif`, `IntegrateAndFire`, `AdaptiveLif`, `Izhikevich`, `HodgkinHuxley`, `ReducedHh`, `SpikingRelu`, `Qif`, `Theta`, `Eif` and `AdEx`. Each is a `Copy` struct with public fields, so those fields are its whole state. The net is its topology, weights and delays. `Net` holds no plastic or other dynamic synapse state, and `Sim` holds none outside the delivery ring, which `state_bytes` already carries. Plasticity rules elsewhere in the crate keep their own state and are not part of a `Sim`.

Restore refuses, each by a named `FullStateError`: a short input (`Truncated`), another magic (`BadMagic`), another version (`UnknownVersion`), a checksum that does not match (`ChecksumMismatch`), another model's bytes (`WrongModel`, `WrongStateLength`), a flag, mode or enum byte out of range (`BadValue`), malformed CSR offsets, a postsynaptic index past the net or a delay past `max_delay` (`InvalidNet`), a ring, `inject`, `touched` or `as_of` that disagrees with the net (`InvalidRing`), bytes after the last field (`TrailingBytes`), a configuration `Sim::new` or `Sim::with_exact_timing` refuses (`Sim`), and a clock that fails `revalidate_public_clock` (`Clock`). The checksum is checked before the fields, so most truncations report `ChecksumMismatch`.

`every_neuron_model_continues_bit_for_bit_after_a_restore` runs each model, and `SpikingRelu` with both resets, on a six-neuron net with delays 0 to 3 and an inhibitory synapse, in every mode the model allows (clocked, event-driven when `EXACT_OVER_GAPS`, exact timing when `EXACT_TIMING`). It runs 137 ticks, exports, restores into a fresh `Sim`, and runs 263 more ticks, requiring the same spikes and the same full-state bytes as the uninterrupted run on every tick. Every run spikes. The golden is a `Lif` net after 50 ticks at period 100000 ns from origin 7000, committed as `tools/fixtures/full-state-v1-lif50.bin`: 970 bytes, sha256 `7d9bc9c1400bd2b14d4d5336bb713b91733353b9e0a17fa6b1852ecbb05617f1`. The embedded `state_bytes` are committed as `tools/fixtures/full-state-v1-lif50-state-bytes.bin`, sha256 `01e52c73cf8376050d5b95581a6a8e15389668ad2f067d6e517b7d94fc753f13`. Both hashes are listed in `tools/fixtures/full-state-v1-lif50.sha256`. The layout was re-parsed outside the crate with Python `struct` and `hashlib`.

### Phase inside one tick

`Sim::step` does these four things, in this order.

1. Take the deliveries whose slot is `t % ring_len` and add their weights into the postsynaptic injection. Each delivery counts one `syn_ops` and one `syn_fetches`.
2. Update neurons. Clocked mode walks neuron index `0..n`. Event-driven mode sorts the touched indices, catch-up jumps the quiet gap, then applies the same bump and step. External current is amperes, empty or length `n`.
3. Post each spike onto the ring at `(t + 1 + delay) % ring_len`.
4. Clear the injection and set `t = t + 1`.

Event-driven touched indices are sorted so `fired` is in neuron order, which is the order clocked mode emits. `Spike`'s derived `Ord` is `(t, source)`. Two spikes from one neuron in one tick under exact timing keep emission order. That is the tie-break this crate implements.

### Delay, late, future, reset, refractory

`delivery_step(step, delay)` is `step + 1 + delay`, checked against `u64` overflow (`TimebaseError::Overflow`). A delay of zero is delivered on the following tick. `a_delayed_synapse_delivers_when_it_says_it_will` pins delay 5 at `source.t + 6`. `Net::delay` is in ticks. The simulator sizes its ring to `max_delay + 1`. `try_step` refuses a delay above that cache before the step runs.

`accept_event_step` adds `max_delay` with checked addition. A horizon that does not fit in a `u64` is `TimebaseError::Overflow`.

`accept_event_step(event, clock, max_delay)` accepts `clock..=clock+max_delay`. An earlier step is `TimebaseError::Late`. A later step is `TimebaseError::BeyondHorizon`. `Train::push` panics when a spike's tick is below the last stored tick. There is no late-event queue.

`Sim::reset_state` restores each neuron, clears the ring and the injection, and leaves `Sim::t` and `Ledger` unchanged. `a_reset_returns_every_neuron_to_rest_and_keeps_the_ledger` pins the ledger half. The receipt test pins the surviving `t`.

Refractory time is seconds on the neuron. Clocked mode holds a cell refractory for `ceil(t_ref / dt)` ticks. Event-driven catch-up rounds the refractory piece up to a tick boundary and walks exact-timing refractory tick by tick. `Neuron::EXACT_OVER_GAPS == false` makes `Sim::new(..., Mode::EventDriven)` return `SimError::NotExactOverGaps`.

NIR `LIF` has no refractory parameter. `Graph::from_net` returns `BridgeError::RefractoryNotRepresentable` when `Lif::t_ref != 0`. NIR fires on `v > v_threshold`. `neuron::Lif` fires on `v >= v_th`. The bridge copies the threshold unchanged.

`AerEvent::t` is microseconds on the wire. `AerEvent::to_event` keeps that integer as the tick. `TrainMap` is the conversion to another tick length. Mixing those microseconds with `Sim::t` without a stated tick length is a time-base mismatch. `same_dt` is the check once both sides are in seconds.

### Controller, sensor, actuator inside this crate

`control::SpikingPid::step(dt, error)` and `control::Pendulum::step(dt, torque_nm)` advance by an `f64` duration. They do not read `Sim::t`. `Pendulum::energy` is mechanical energy of that pendulum, joules of `T + U`. It is not a meter reading.

`MeterReceipt::unmetered` is the reading in this workspace. `measured_joules` is `None`. `MeterReceipt::synthetic_fixture` is labelled `synthetic` and also returns `None`. No wall, board, or SoC sample was taken.

## Proposed joint step

This schedule is a proposal. No function in either repository runs it.

Both sides hold the same `dt` bits, checked with `same_dt`, and the same integer `step`. Ferromotion would have to expose that integer. Today `DynamicsLab::time` is an accumulated `f64`, so a long run can drift from `step as f64 * dt`. Adopting the integer and multiplying once is the ferromorphic rule. Whether Ferromotion keeps the `f64` accumulator is negotiable.

At the start of step `k`:

1. Sense. Read plant state that is current at step `k`. Spikes stamped `k` do not exist yet.
2. Control. A command may use spikes with `t < k` and the plant state from (1). `ChunkClock`'s `frozen` count stays inside Ferromotion. This crate does not call it.
3. Actuate. Torque is constant across the one shared `dt`. Substeps inside `DynamicsLab::step` stay inside Ferromotion.
4. The spiking network runs `Sim::step` for tick `k`. Spikes are stamped `k` and become visible to the controller at step `k + 1`, because delivery is `k + 1 + delay`.

A sensor event that arrives with a step below `k` is late and is rejected. A command that names a step above `k + max_delay` is rejected. Zero-delay actuation means the torque of step `k` affects the plant during step `k`, and the spikes caused by that step are visible at `k + 1`. Making spikes visible inside step `k` would be a same-tick feedback loop. This crate's delivery rule does not do that, and changing it is negotiable only together with `the_two_modes_produce_the_same_spike_train`.

## NIR and NeuroBench status beside this draft

neuromorphs/NIR commit `563c58b45873429e3b1b6f71763ec334ceb981d5` is SPDX BSD-3-Clause, copyright 2023 NIR Team. The installed build reports `1.0.9.dev4+g563c58b45`. PyPI `nir` 1.0.8 is tag `v1.0.8`, four commits behind that pin. `CubaLI` from the pin is stored in `nir::CubaLi`, round-trips in the text graph, and `Graph::to_net` returns `BridgeError::UnsupportedNode`. Official `.nir` files are HDF5. This crate does not read them. `tools/nir_hdf5_oracle.py` reads five paper fixtures from that commit through the `nir` package, emits text, and checks parameter bits against `examples/nir_exchange`. `lif_rockpool.nir` fails `nir.read(type_check=True)` because the LIF output shape is `[1]` and the Output node stores `[1, 1, 1]`. The text keeps `[1, 1, 1]`, and `Graph::validate` returns `ShapeMismatch` on that edge. `cnn_sinabs.nir` writes `Flatten` `end_dim=-1`. The reader stores the last axis, which is `2` for size `[8, 4, 4]`. `nirtorch` commit `1ad5e67ce373ebfc82347209be321b7f1b7c44e6` (reported `2.7.dev5+g1ad5e67ce`, BSD-3-Clause) maps an Affine, bias included, and rejects a LIF: the default map has no LIF entry.

NeuroBench commit `e521c28f5798cb40bb9423758bf066dad53fe070` is tag `2.3.0`, Apache-2.0. `metrics::smape` follows that harness's `200 * mean(|p-y|/(|p|+|y|))` arithmetic, with a zero denominator contributing 200. `metrics::r_squared` is one column. `examples/r2_columns` averages the two columns the way harness `R2.compute` does, using population variance. A constant column is `MetricError::ZeroVariance` here.

Mackey–Glass data is Hugging Face dataset `NeuroBench/mackey_glass`, card license CC-BY-4.0, file `data.tar.gz` sha256 `5e7c2b62a5135b744e7b49f103f58a2d74c70fe2dae67890cd5f93a6110fdf7c`. Hyperparameters sha256 `1bece9503c92b16c68ad9bb260cea55d3f8ec24af6172dfcb85ba5153c848c52`. `tools/neurobench_mackey.py` runs the example echo-state network at `repeat=1`, `seed_id=0`, `start_offset=0`, tau 17 through 30, on the test index range. On torch `2.7.1+cpu` the harness mean sMAPE is `26.846464407283186`. Rust `examples/smape_pair` on those prediction bytes agrees within `1e-13` per tau. That replay is not a Rust reservoir step. `tools/mackey_discrepancy.py` repeats the fit with the example's `abs(w[0])` scale and, separately, with the max-modulus eigenvalue moved to index 0. Torch `2.7.1+cpu` gives means `26.846464407283186` and `25.064494820337803`. Torch `2.0.1+cpu` gives `22.90636168489557` and `24.750333532690522`. The comment `40.803375080880265` is none of those four. Per-tau rows are in `tools/fixtures/mackey_discrepancy_torch271.json` and `tools/fixtures/mackey_discrepancy_torch201.json`. Eigenvalue order does not produce the comment. `tools/export_heldout_tables.py` writes the post-fit `Win`, `W`, `Wout` and reservoir, without fitting on the test split. `tests/heldout_tables.rs` loads those tables. Teacher forcing matches the upstream series to `1e-12`. The first autonomous step matches to `1e-12`. Later autonomous samples diverge on unstable reservoirs: tau 30 reaches `1e-8` at step 551 and the end-point residual is not a meaningful distance. That split is recorded in `tools/fixtures/heldout_rust_inference.txt`. `examples/smape_pair` stays the metric-replay check. Speech Commands and MSWC were not run.

Primate Reaching is Zenodo record 583331, license CC-BY-4.0. All six official sessions were scored with the 2D ANN checkpoints at NeuroBench `e521c28`, `train_ratio=0.5`, `bin_width=0.004`, `num_steps=1`, `biological_delay=0`, torch `2.7.1+cpu`, NeuroBench `2.3.0`. The harness R2 values are `indy_20160622_01` `0.6337745189666748` (md5 `c33d5fff31320d709d23fe445561fb6e`, checkpoint sha256 `4bf2b48c7da6b6905127e6f2be7b164a531d545c6375c567ad3ac115e24f7271`, 132745 test rows), `indy_20160630_01` `0.5250669717788696` (md5 `197413a5339630ea926cbd22b8b43338`, checkpoint `14dcf4091ef8e4b13e76e5cadd74da6fbaf09756c70bcebca40dd5256882ffc4`, 107444), `indy_20170131_02` `0.6211199760437012` (md5 `2790b1c869564afaa7772dbf9e42d784`, checkpoint `fa44b369b3d7e387d1cb37a5097530abb37adae83ea409610de02a9c0d14d242`, 52116), `loco_20170210_03` `0.572067379951477` (md5 `4cae63b58c4cb9c8abd44929216c703b`, checkpoint `e91b129d3fa18a18937c6cf719c34345e553edfb6b7d4b79986b69fbda74efc8`, 137545), `loco_20170215_02` `0.4740315079689026` (md5 `739b70762d838f3a1f358733c426bb02`, checkpoint `b39fe1b8c89bd49bab41a5d48c353d3f1702ec1b29a64d5cd15d165960ca5007`, 76537), and `loco_20170301_05` `0.6281191110610962` (md5 `47342da09f9c950050c9213c3df38ea3`, checkpoint `89b0fd750750fc2a650c823b8e271d49aef4044cb82e269b75d19c6909964d74`, 113636). The mean of those six is `0.5756965776284536`. `examples/r2_columns` remains a metric replay of saved predictions. `WindowAnn` on the exported checkpoints, with the zero row and window 50, matches the upstream `f32` predictions to `1.34e-6` absolute on every session. A window of 49 and an empty buffer both miss. Energy is `Unmetered`.

`src/nir/nirdata.rs` holds `TimeGridded`, `EventData` and `ValuedEventData` for the shapes in that NIR commit's `docs/source/nirdata.md`. `time_shift` must lie in `[0, dt)`. Valued events convert to a grid. `ValuedEventData::to_events` returns `NirDataError::Unsupported`.
