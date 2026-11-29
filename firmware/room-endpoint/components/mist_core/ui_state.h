// SPDX-License-Identifier: MIT
// Part of MIST.AI, released under the MIT License; see LICENSE at the repository root.
//
// Controls and lights (plan Design item 7). The LEDs follow, by priority, a ring, the mute
// switch, a lost connection, then her `state_cycle` state. The name model runs while connected
// and unmuted; the "stop" model while unmuted and either a ring plays or she speaks. A single
// press stops a ring or, while she speaks, interrupts her; a double press snoozes a ring. "Stop"
// said during a ring stops it; said during her speech it is the uplink's `barge_in`, not an
// action here. No button event opens the microphone: there is no push-to-talk.
//
// The dial (plan v4, A13) sets the user volume `v`, from 0 to 1, one step of 0.05 per detent,
// held to the range; with nothing saved `v` is `kDefaultVolume`. The speaker level the player
// hands the I2S speaker's `set_volume` is `0.4 + 0.45 * v`, the published Voice PE config's
// remap (-28.5 dB to +10.5 dB on the AIC3204, whose byte is `-127 + level * 175` in 0.5 dB
// steps), and 0, which mutes the DAC, when `v` is 0. While a ring plays the level is that of
// `max(v, ring floor)`, capped at `kUnityLevel` (byte 0, 0 dB), so a near-full-scale tone never
// clips. `kDefaultVolume` is the `v` whose level writes byte 0: the loudest level at which no
// PCM16 input clips in the DAC.
//
// The ring's own bound (mist-voice-pe v5, Design item 2). Her state changes on an inbound
// `state_cycle` and resets to idle on a disconnect; the server does not always send `idle` when
// work ends, so every state but idle carries a bound the device keeps on its own clock, with no
// message needed from the server. `expire`, called on every pass of the player's loop, sets idle
// once a bound has passed:
// - `listen` or `attend`: the listen bound (`uplink_cap_ms` plus `kClosedGraceMs`) after the last
//   inbound state, or `kClosedGraceMs` after an uplink-closing `voice_decision` (`dropped`,
//   `wake_rejected`, `wake_lost`) unless a state arrives first;
// - `think`: `kThinkBoundMs` after the last inbound state;
// - `speak`: `kSpeakSilentBoundMs` after the later of the last inbound state and the last
//   `expire` call that saw audio playing (the player passes true only while a reply plays, its
//   prebuffer queued, and its audio is still in the player's FIFO or the speaker chain), so a long
//   reply never expires and silence after it does.
// The state under a mute or a ring expires too, so neither brings back a stale state. Times are
// `millis()` values compared by unsigned subtraction, so its 49.7-day wrap is harmless.
//
// Threading: one task calls every method.

#pragma once

#include <cstdint>

#include "codec.h"

namespace mist_core {

enum class LedPattern : uint8_t {
  Disconnected,
  Muted,
  Idle,
  Attend,
  Listen,
  Think,
  Speak,
  Ringing,
};

enum class ButtonEvent : uint8_t { SinglePress, DoublePress, LongPress };

// What a press, or the stop word, asks for. `Interrupt` goes out as the `interrupt` control
// message; none of these touches the uplink.
enum class ButtonAction : uint8_t { None, StopRing, SnoozeRing, Interrupt };

class UiState {
 public:
  // One dial detent.
  static constexpr float kDialStep = 0.05f;
  // For `v` above 0 the level is `kLevelFloor + kLevelSpan * v`.
  static constexpr float kLevelFloor = 0.4f;
  static constexpr float kLevelSpan = 0.45f;
  // The level that writes AIC3204 byte 0 (0 dB): 127 / 175.
  static constexpr float kUnityLevel = 127.0f / 175.0f;
  // With nothing saved: level 0.7258, byte 0. Any `v` from 0.711 to 0.737 writes byte 0; this
  // one sits inside that span with room for float error on either side.
  static constexpr float kDefaultVolume = 0.724f;
  // `${ring_volume_floor}`'s default, on the same scale as `v`.
  static constexpr float kDefaultRingFloor = 0.6f;

  // How long `listen` or `attend` stays up after the uplink has closed. The device streams
  // nothing once its uplink closes, so after a closing decision, or after the cap, the server
  // hears nothing more to listen to; 2 s leaves room for the `state_cycle` it may still send.
  static constexpr uint32_t kClosedGraceMs = 2000;
  // The longest `think` stays up with no inbound state. A real think that runs longer is shown
  // idle until the next state (`speak` restores it); one that never ends must not spin forever.
  static constexpr uint32_t kThinkBoundMs = 60000;
  // How long `speak` stays up with no inbound state and no audio playing: past a lost
  // `playback_done` or a reply that never plays, the ring stops showing speech.
  static constexpr uint32_t kSpeakSilentBoundMs = 20000;

  // A lost connection forgets her state: a new session starts idle.
  void set_connected(bool connected);
  void set_muted(bool muted) { muted_ = muted; }
  // A state with no time: no bound applies to it until a timed state replaces it.
  void set_state(MistState state);
  // An inbound state and the `millis()` it arrived at; it restarts the bound's clock and cancels
  // the grace of an earlier closing decision.
  void set_state_at(MistState state, uint32_t now_ms);
  // The bound of `listen` and `attend` with no inbound state: the player sets the uplink's cap
  // plus `kClosedGraceMs`.
  void set_listen_bound_ms(uint32_t ms) { listen_bound_ms_ = ms; }
  // An inbound `voice_decision` that closes the uplink (`dropped`, `wake_rejected`,
  // `wake_lost`): `listen` or `attend` goes idle `kClosedGraceMs` later unless a state arrives
  // first. A later decision does not extend the grace.
  void note_uplink_closed(uint32_t now_ms);
  // Sets idle once the current state's bound has passed; true on that call only.
  // `audio_playing` is whether a reply plays now, which keeps `speak` up.
  bool expire(uint32_t now_ms, bool audio_playing);
  // The `millis()` of the last timed inbound state, for the player's expiry warning.
  uint32_t state_at_ms() const { return state_at_ms_; }
  void set_ringing(bool ringing) { ringing_ = ringing; }

  LedPattern led() const;
  bool wake_model_enabled() const { return connected_ && !muted_; }
  bool stop_model_enabled() const {
    return !muted_ && (ringing_ || (connected_ && state_ == MistState::Speak));
  }

  ButtonAction on_button(ButtonEvent event) const;
  // A detection by the stop model. During a ring it stops the ring; otherwise nothing here (the
  // uplink sends `barge_in` while she speaks).
  ButtonAction on_stop_word() const;

  // The user volume `v`, from 0 to 1; anything outside, or NaN, is held to the range.
  void set_volume(float volume) { volume_ = clamp(volume); }
  float volume() const { return volume_; }
  // The volume read back from preferences at boot: `found` false or a NaN keeps the default.
  void restore_volume(bool found, float saved);
  // Moves the volume by `steps` dial detents and returns the new value.
  float on_dial(int steps);

  // The quietest a ring plays, on the scale of `v`; held to 0 to 1.
  void set_ring_floor(float floor) { ring_floor_ = clamp(floor); }
  float ring_floor() const { return ring_floor_; }

  // The level for the I2S speaker's `set_volume`, from the volume and, during a ring, the floor.
  float speaker_level() const;

  bool connected() const { return connected_; }
  bool muted() const { return muted_; }
  bool ringing() const { return ringing_; }
  MistState state() const { return state_; }

 private:
  static float clamp(float volume);
  static float level_for(float volume);
  void set_idle();

  bool connected_ = false;
  bool muted_ = false;
  bool ringing_ = false;
  MistState state_ = MistState::Idle;
  // The ring's bound: whether the state has a time, that time, a pending closing decision, and
  // the last `expire` pass in this state that saw audio playing.
  bool timed_ = false;
  uint32_t state_at_ms_ = 0;
  // The uplink's default cap (`uplink_cap_ms`, 30 s) plus the grace, until the player sets it.
  uint32_t listen_bound_ms_ = 30000 + kClosedGraceMs;
  bool closed_ = false;
  uint32_t closed_at_ms_ = 0;
  bool heard_audio_ = false;
  uint32_t audio_at_ms_ = 0;
  float volume_ = kDefaultVolume;
  float ring_floor_ = kDefaultRingFloor;
};

}  // namespace mist_core
