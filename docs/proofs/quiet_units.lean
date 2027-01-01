/- Units without diagnostics are found again whatever the terminal is.

Rust: `crates/forge-tool/src/wrapper.rs` (`is_quiet`, `rendered_key`, `Unit::stored_under`, the check
`rendered_alike` in `Unit::restore`, and the lookup in `run_unit`, which tries `K1` and then
`rendered_key(K1, flags)`). The second half is about stores that earlier versions wrote to as well.

Model. `Flags` are the values of `--color` and `--diagnostic-width`. rustc writes one line per message.
`line` gives its text: artifact notifications and `unused_extern` reports do not read the flags
(`compiler/rustc_errors/src/json.rs`, `emit_unused_externs` and `emit_artifact_notification` serialize
only their own fields), a diagnostic does (its `rendered` field). `compile` is what rustc prints for the
unit with the key `K1`: `K1` does not contain the flags.

Gaps between model and code:
* `is_quiet` looks at the first bytes of a line, the model at the kind of the message. They agree as long as
  rustc writes `$message_type` first, as serde does for a tagged enum. A line in any other form counts as not quiet.
* Keys are values here, so two different keys never collide (BLAKE3 in the code).
* The store keeps one text per key here; the code keeps several units per key, told apart by their sources.
* That `K1` covers all else rustc reads is assumed, as for every other unit of the store. -/
namespace QuietUnits

structure Flags where
  color : Nat
  width : Nat
  deriving DecidableEq

inductive Msg where
  | artifact (path : Nat)
  | unusedExtern (level : Nat) (names : List Nat)
  | diagnostic (text : Nat)

/-- What is written for one message. Only a diagnostic depends on the flags. -/
inductive Line where
  | artifact (path : Nat)
  | unusedExtern (level : Nat) (names : List Nat)
  | diagnostic (text : Nat) (rendered : Nat × Nat)
  deriving DecidableEq

def line (f : Flags) : Msg → Line
  | .artifact p => .artifact p
  | .unusedExtern l n => .unusedExtern l n
  | .diagnostic t => .diagnostic t (f.color, f.width)

def print (f : Flags) (ms : List Msg) : List Line := ms.map (line f)

/-- `is_quiet`: reads the printed text, not the messages. -/
def quietLine : Line → Bool
  | .artifact _ | .unusedExtern _ _ => true
  | .diagnostic _ _ => false

def isQuiet (out : List Line) : Bool := out.all quietLine

/-- `is_quiet` before this change. -/
def isQuietOld (out : List Line) : Bool := out.all fun | .artifact _ => true | _ => false

inductive Key where
  | plain (k1 : Nat)
  | rendered (k1 : Nat) (f : Flags)
  deriving DecidableEq

def storedUnder (quiet : List Line → Bool) (k1 : Nat) (f : Flags) (out : List Line) : Key :=
  if quiet out then .plain k1 else .rendered k1 f

abbrev Store := Key → Option (List Line)

def put (s : Store) (k : Key) (out : List Line) : Store := fun k' => if k' = k then some out else s k'

/-- The lookup of `run_unit`. -/
def lookup (s : Store) (k1 : Nat) (f : Flags) : Option (List Line) :=
  (s (.plain k1)).orElse fun _ => s (.rendered k1 f)

/-- Stores that builds can make: each step compiles some unit with some flags and stores it. -/
inductive Reach (quiet : List Line → Bool) (compile : Nat → List Msg) : Store → Prop
  | empty : Reach quiet compile fun _ => none
  | build {s} (k1 : Nat) (f : Flags) : Reach quiet compile s →
      Reach quiet compile (put s (storedUnder quiet k1 f (print f (compile k1))) (print f (compile k1)))

/-- A quiet text is the same for all flags. -/
theorem quiet_same (f g : Flags) : ∀ ms, isQuiet (print f ms) = true → print f ms = print g ms
  | [], _ => rfl
  | m :: ms, h => by
      simp only [isQuiet, print, List.map_cons, List.all_cons, Bool.and_eq_true] at h
      have ih := quiet_same f g ms h.2
      simp only [print] at ih
      cases m with
      | artifact p => simp [print, line, ih]
      | unusedExtern l n => simp [print, line, ih]
      | diagnostic t => exact absurd h.1 (by simp [line, quietLine])

/-- What the store holds under each key is what rustc prints with the flags of a lookup that finds it. -/
theorem stored_right {compile : Nat → List Msg} {s : Store} (r : Reach isQuiet compile s) :
    (∀ k1 out, s (.plain k1) = some out → ∀ g, out = print g (compile k1)) ∧
    (∀ k1 g out, s (.rendered k1 g) = some out → out = print g (compile k1)) := by
  induction r with
  | empty => exact ⟨fun _ _ h => by simp at h, fun _ _ _ h => by simp at h⟩
  | @build s k f _ ih =>
      by_cases q : isQuiet (print f (compile k)) = true
      · refine ⟨fun k1 out h g => ?_, fun k1 g out h => ?_⟩
        · simp only [put, storedUnder, q, ite_true, Key.plain.injEq] at h
          split at h
          · next e => subst e; cases h; exact quiet_same f g _ q
          · exact ih.1 k1 out h g
        · simp only [put, storedUnder, q, ite_true, reduceCtorEq, ite_false] at h
          exact ih.2 k1 g out h
      · refine ⟨fun k1 out h g => ?_, fun k1 g out h => ?_⟩
        · simp only [put, storedUnder, q, ite_false, reduceCtorEq, Bool.false_eq_true] at h
          exact ih.1 k1 out h g
        · simp only [put, storedUnder, q, Bool.false_eq_true, ite_false, Key.rendered.injEq] at h
          split at h
          · next e => obtain ⟨rfl, rfl⟩ := e; cases h; rfl
          · exact ih.2 k1 g out h

/-- **Sound**: a hit replays exactly what a compilation with the flags of this build prints. -/
theorem hit_eq_fresh {compile : Nat → List Msg} {s : Store} (r : Reach isQuiet compile s)
    (k1 : Nat) (g : Flags) (out : List Line) (h : lookup s k1 g = some out) :
    out = print g (compile k1) := by
  have := stored_right r
  unfold lookup at h
  cases e : s (.plain k1) with
  | some o => rw [e] at h; cases h; exact this.1 k1 _ e g
  | none => rw [e] at h; exact this.2 k1 g out h

/-- **Useful**: a unit that prints no diagnostic is found with all flags once it was built with some. -/
theorem quiet_always_found (compile : Nat → List Msg) (s : Store) (k1 : Nat) (f g : Flags)
    (q : isQuiet (print f (compile k1)) = true) :
    lookup (put s (storedUnder isQuiet k1 f (print f (compile k1))) (print f (compile k1))) k1 g
      = some (print g (compile k1)) := by
  simp [lookup, put, storedUnder, q, ← quiet_same f g _ q]

/-- The slowness: before, a unit that only reports unused externs was not found with another width. -/
theorem old_misses : ∃ (compile : Nat → List Msg) (f g : Flags),
    lookup (put (fun _ => none) (storedUnder isQuietOld 0 f (print f (compile 0))) (print f (compile 0))) 0 g = none :=
  ⟨fun _ => [.unusedExtern 0 []], ⟨0, 100⟩, ⟨0, 140⟩, by decide⟩

/-- The guard is needed: when diagnostics count as quiet too, a hit replays text for another terminal. -/
theorem diagnostics_must_not_be_quiet : ∃ (compile : Nat → List Msg) (s : Store) (g : Flags) (out : List Line),
    Reach (fun _ => true) compile s ∧ lookup s 0 g = some out ∧ out ≠ print g (compile 0) :=
  ⟨fun _ => [.diagnostic 7], _, ⟨0, 140⟩, _, .build 0 ⟨0, 100⟩ .empty, rfl, by decide⟩

/-! ## Stores shared with earlier versions, and the check in `Unit::restore` -/

/-- As `Reach`, but every step is by this version or by one from before the change. -/
inductive Mixed (compile : Nat → List Msg) : Store → Prop
  | empty : Mixed compile fun _ => none
  | new {s} (k1 : Nat) (f : Flags) : Mixed compile s →
      Mixed compile (put s (storedUnder isQuiet k1 f (print f (compile k1))) (print f (compile k1)))
  | old {s} (k1 : Nat) (f : Flags) : Mixed compile s →
      Mixed compile (put s (storedUnder isQuietOld k1 f (print f (compile k1))) (print f (compile k1)))

/-- `rendered_alike`: may a unit with these flags replay `out`, found under `key`? -/
def accepts (k1 : Nat) (g : Flags) (key : Key) (out : List Line) : Bool :=
  key == .rendered k1 g || (key == .plain k1 && isQuiet out)

/-- The check before this change: the key `out` would be stored under now. -/
def acceptsStrict (k1 : Nat) (g : Flags) (key : Key) (out : List Line) : Bool :=
  storedUnder isQuiet k1 g out == key

/-- The lookup of `run_unit`, with the check: a refused entry is passed over. -/
def restore (acc : Nat → Flags → Key → List Line → Bool) (s : Store) (k1 : Nat) (g : Flags) : Option (List Line) :=
  ((s (.plain k1)).filter (acc k1 g (.plain k1))).orElse fun _ => (s (.rendered k1 g)).filter (acc k1 g (.rendered k1 g))

theorem old_quiet_is_quiet (out : List Line) (h : isQuietOld out = true) : isQuiet out = true := by
  simp only [isQuietOld, isQuiet, List.all_eq_true] at h ⊢
  intro l m
  have := h l m
  cases l <;> simp_all [quietLine]

/-- One step of either version keeps what `stored_right` says, and only quiet text under `K1`. -/
theorem step_right {compile : Nat → List Msg} {s : Store} (quiet : List Line → Bool)
    (hq : ∀ out, quiet out = true → isQuiet out = true) (k : Nat) (f : Flags)
    (ih : (∀ k1 out, s (.plain k1) = some out → isQuiet out = true ∧ ∀ g, out = print g (compile k1)) ∧
      (∀ k1 g out, s (.rendered k1 g) = some out → out = print g (compile k1))) :
    let t := put s (storedUnder quiet k f (print f (compile k))) (print f (compile k))
    (∀ k1 out, t (.plain k1) = some out → isQuiet out = true ∧ ∀ g, out = print g (compile k1)) ∧
      (∀ k1 g out, t (.rendered k1 g) = some out → out = print g (compile k1)) := by
  by_cases q : quiet (print f (compile k)) = true
  · refine ⟨fun k1 out h => ?_, fun k1 g out h => ?_⟩
    · simp only [put, storedUnder, q, ite_true, Key.plain.injEq] at h
      split at h
      · next e => subst e; cases h; exact ⟨hq _ q, fun g => quiet_same f g _ (hq _ q)⟩
      · exact ih.1 k1 out h
    · simp only [put, storedUnder, q, ite_true, reduceCtorEq, ite_false] at h
      exact ih.2 k1 g out h
  · refine ⟨fun k1 out h => ?_, fun k1 g out h => ?_⟩
    · simp only [put, storedUnder, q, ite_false, reduceCtorEq, Bool.false_eq_true] at h
      exact ih.1 k1 out h
    · simp only [put, storedUnder, q, Bool.false_eq_true, ite_false, Key.rendered.injEq] at h
      split at h
      · next e => obtain ⟨rfl, rfl⟩ := e; cases h; rfl
      · exact ih.2 k1 g out h

theorem mixed_right {compile : Nat → List Msg} {s : Store} (r : Mixed compile s) :
    (∀ k1 out, s (.plain k1) = some out → isQuiet out = true ∧ ∀ g, out = print g (compile k1)) ∧
    (∀ k1 g out, s (.rendered k1 g) = some out → out = print g (compile k1)) := by
  induction r with
  | empty => exact ⟨fun _ _ h => by simp at h, fun _ _ _ h => by simp at h⟩
  | new k f _ ih => exact step_right isQuiet (fun _ h => h) k f ih
  | old k f _ ih => exact step_right isQuietOld old_quiet_is_quiet k f ih

/-- **The check costs no hit**: whatever versions wrote the store, it refuses nothing a lookup finds. -/
theorem check_refuses_nothing {compile : Nat → List Msg} {s : Store} (r : Mixed compile s) (k1 : Nat) (g : Flags) :
    restore accepts s k1 g = lookup s k1 g := by
  have h := mixed_right r
  have p : (s (.plain k1)).filter (accepts k1 g (.plain k1)) = s (.plain k1) := by
    cases e : s (.plain k1) with
    | none => rfl
    | some o => simp [Option.filter, accepts, (h.1 k1 o e).1]
  have q : (s (.rendered k1 g)).filter (accepts k1 g (.rendered k1 g)) = s (.rendered k1 g) := by
    cases e : s (.rendered k1 g) with
    | none => rfl
    | some o => simp [Option.filter, accepts]
  simp only [restore, lookup, p, q]

/-- **Sound with mixed versions**: a restored unit replays what a compilation with these flags prints. -/
theorem restored_eq_fresh {compile : Nat → List Msg} {s : Store} (r : Mixed compile s)
    (k1 : Nat) (g : Flags) (out : List Line) (h : restore accepts s k1 g = some out) :
    out = print g (compile k1) := by
  rw [check_refuses_nothing r] at h
  have m := mixed_right r
  unfold lookup at h
  cases e : s (.plain k1) with
  | some o => rw [e] at h; cases h; exact (m.1 k1 _ e).2 g
  | none => rw [e] at h; exact m.2 k1 g out h

/-- What the check is for: in *any* store, damaged or not, it never replays a diagnostic found under `K1`. -/
theorem nothing_loud_from_plain (s : Store) (k1 : Nat) (g : Flags) (out : List Line)
    (e : s (.rendered k1 g) = none) (h : restore accepts s k1 g = some out) : isQuiet out = true := by
  simp only [restore, e, Option.filter_none] at h
  cases p : s (.plain k1) with
  | none => simp [p] at h
  | some o =>
      simp only [p, Option.filter, accepts] at h
      by_cases q : isQuiet o = true
      · simp [q] at h; exact h ▸ q
      · simp [q] at h

/-- The defect the review found: the strict check refuses a unit an earlier version stored, with the same flags. -/
theorem strict_refuses_old : ∃ (compile : Nat → List Msg) (s : Store) (g : Flags),
    Mixed compile s ∧ restore acceptsStrict s 0 g = none ∧ restore accepts s 0 g = some (print g (compile 0)) :=
  ⟨fun _ => [.unusedExtern 0 []], _, ⟨0, 100⟩, .old 0 ⟨0, 100⟩ .empty, by decide, by decide⟩

#print axioms restored_eq_fresh
#print axioms check_refuses_nothing
#print axioms nothing_loud_from_plain
#print axioms strict_refuses_old
#print axioms hit_eq_fresh
#print axioms quiet_always_found
#print axioms old_misses
#print axioms diagnostics_must_not_be_quiet
end QuietUnits
