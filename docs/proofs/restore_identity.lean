/- The id of a restored dependency names the bytes on disk.

Rust: `crates/forge-tool/src/store.rs` (`ReadLease::take`, `ReadLease::identity`, `FileIdentity::exact`,
`StagedOutput::publish_proven`, `FileIdentity::proven_stamp`, `FileIdentity::holds`) and
`crates/forge-tool/src/wrapper.rs` (`extern_stamp_holds`, `extern_id`). Only proven stamps are modelled: all others
keep the rule they had (`settled`).

Model. A file system is a map from a path to an inode number, and from an inode number to a file. A
`File` has its bytes, the fields of `FileIdentity`, the count of its writers, and whether a lease on it is
still whole. A run is a list of `Op`: what any process can do, Forge's own rename included. `Step` says what the
kernel does for each. `restore` is the order of `publish_proven`: lease, verify (`bytes = blob`), any
operations of others, rename, any operations of others, read the identity, then ask for the lease.

Assumptions, each a hypothesis or a rule of `Step`, and where it comes from:
 A1 `F_SETLEASE` is refused while a writer has the file open or mapped (`lease`), and an open for writing
    breaks the lease (`openW`). Bytes only change through a writer (`write`), but for one way: an open for reading
    with `O_TRUNC` empties the file and leaves the lease whole (`trunc`; `fs/namei.c`, `handle_truncate`).
 A2 A change of a file whose `ctime` was read gives it a `ctime` it never had (`write`, `setMtime`, `rename`
    take a `ctime` from a counter that only grows). This is `FileIdentity::exact`: multigrain timestamps.
    Only for a file system that sees every write: on tmpfs a write through a mapping whose page was read first
    changes no time (`mm/shmem.c` has no `page_mkwrite`), which `silent_write_hides` shows. `multigrain::stamps`
    leaves tmpfs out. The kernel gives this for the wall clock. The model does not cover a clock set back to the very same nanosecond, nor
    an inode that is written back, evicted, loaded and changed again within the tick (4 ms) of its `ctime`.
 A3 The `ctime` cannot be set by a program, only the `mtime` (`setMtime`).
 A4 A new file never has the identity of an older one: a reused inode number comes with a new `ctime` (`create`).
Gaps between model and code:
 * A copy is written and never read back, so its bytes are not verified under a lease. `restore` is not a model of
   it, and the code gives it no proven stamp (`StagedOutput::lease`).
 * `dev` and `ino` are one field `ino` in the main theorem; the counterexamples treat them apart.
 * A write through a mapping changes the `ctime` at its first fault, and later writes to the same page do not. A
   lease excludes every mapping from before the stamp, so the first write after it faults. The model counts
   every write as such a first one.
 * The record is text, and its rename is atomic. The model keeps the identity as a value.
 * The code reads the identity and then asks for the lease; the model does both at once. A lease that is whole
   later was whole before, so the answer is the one the model gives at the moment of the read.
 * Bytes are values: BLAKE3 is taken to have no collisions, as everywhere in the store.
 * Writes below the file system (to the block device, or damaged memory) are outside the model, as before. -/
namespace RestoreIdentity

structure Identity where
  ino : Nat
  len : Nat
  mtime : Nat
  ctime : Nat
  deriving DecidableEq

structure File where
  bytes : List Nat
  mtime : Nat
  ctime : Nat
  writers : Nat
  lease : Bool

/-- The disk, and the next unused `ctime` (A2). -/
structure Disk where
  file : Nat → Option File
  path : Nat → Option Nat
  clock : Nat

/-- `FileIdentity::from_file`. -/
def ident (i : Nat) (f : File) : Identity := ⟨i, f.bytes.length, f.mtime, f.ctime⟩

/-- `FileIdentity::from_path`. -/
def atPath (d : Disk) (p : Nat) : Option Identity :=
  (d.path p).bind fun i => (d.file i).map (ident i)

def bytesAt (d : Disk) (p : Nat) : Option (List Nat) :=
  (d.path p).bind fun i => (d.file i).map File.bytes

inductive Op where
  | openW (i : Nat)
  | closeW (i : Nat)
  | write (i : Nat) (bytes : List Nat)
  | trunc (i : Nat)
  | setMtime (i : Nat) (t : Nat)
  | rename (src dst : Nat)
  | create (i : Nat) (p : Nat) (bytes : List Nat) (t : Nat)
  | unlink (p : Nat)

def setFile (d : Disk) (i : Nat) (f : File) : Disk :=
  { d with file := fun j => if j = i then some f else d.file j, clock := d.clock + 1 }

/-- What the kernel does. An operation that is not possible changes nothing. -/
def step (d : Disk) : Op → Disk
  | .openW i => match d.file i with
    | some f => { d with file := fun j => if j = i then some { f with writers := f.writers + 1, lease := false } else d.file j }
    | none => d
  | .closeW i => match d.file i with
    | some f => { d with file := fun j => if j = i then some { f with writers := f.writers - 1 } else d.file j }
    | none => d
  | .write i b => match d.file i with
    | some f => if f.writers = 0 then d else setFile d i { f with bytes := b, mtime := d.clock, ctime := d.clock }
    | none => d
  | .trunc i => match d.file i with
    | some f => setFile d i { f with bytes := [], mtime := d.clock, ctime := d.clock }
    | none => d
  | .setMtime i t => match d.file i with
    | some f => setFile d i { f with mtime := t, ctime := d.clock }
    | none => d
  | .rename src dst => match d.path src with
    | some i => match d.file i with
      | some f =>
        { setFile d i { f with ctime := d.clock } with
          path := fun q => if q = dst then some i else if q = src then none else d.path q }
      | none => d
    | none => d
  | .create i p b t => match d.file i with
    | some _ => d
    | none =>
      { setFile d i ⟨b, t, d.clock, 0, false⟩ with path := fun q => if q = p then some i else d.path q }
  | .unlink p => { d with path := fun q => if q = p then none else d.path q }

def run (d : Disk) (ops : List Op) : Disk := ops.foldl step d

/-- Every `ctime` on the disk was given out before. -/
def Sane (d : Disk) : Prop := ∀ i f, d.file i = some f → f.ctime < d.clock

/-- While the lease of `i` is whole there is no writer, and the bytes are still `b`, or none are left. -/
def Leased (i : Nat) (b : List Nat) (d : Disk) : Prop :=
  ∃ f, d.file i = some f ∧ (f.lease = true → f.writers = 0 ∧ (f.bytes = b ∨ f.bytes = []))

/-- The file `i` still has the bytes `b`, or a `ctime` after `c`. -/
def Kept (i c : Nat) (b : List Nat) (d : Disk) : Prop :=
  c < d.clock ∧ ∃ f, d.file i = some f ∧ (f.ctime = c → f.bytes = b)

theorem sane_step (d : Disk) (h : Sane d) (o : Op) : Sane (step d o) := by
  intro i f hf
  cases o <;> simp only [step] at hf ⊢ <;> repeat' split at hf
  all_goals simp_all [setFile, Sane]
  all_goals first
    | (exact h i f hf)
    | (split at hf
       · first
         | (cases hf; simp_all; done)
         | (cases hf; simpa using h _ _ (by assumption))
         | (cases hf; simp)
       · first
         | exact Nat.lt_succ_of_lt (h i f hf)
         | exact h i f hf)

/-- Bytes of a leased file: `b` or nothing while the lease is whole, whatever anybody does. -/
theorem leased_step (i : Nat) (b : List Nat) (d : Disk) (h : Leased i b d) (o : Op) : Leased i b (step d o) := by
  obtain ⟨f, hf, hl⟩ := h
  cases o with
  | openW j =>
    simp only [step]; split
    · rename_i g hg
      by_cases hj : i = j
      · subst hj; exact ⟨_, by simp; rfl, by simp⟩
      · exact ⟨f, by simp [hj, hf], hl⟩
    · exact ⟨f, hf, hl⟩
  | closeW j =>
    simp only [step]; split
    · rename_i g hg
      by_cases hj : i = j
      · subst hj
        rw [hf] at hg; cases hg
        refine ⟨_, by simp; rfl, ?_⟩
        intro hh; have := hl hh; simp [this]
      · exact ⟨f, by simp [hj, hf], hl⟩
    · exact ⟨f, hf, hl⟩
  | write j c =>
    simp only [step]; split
    · rename_i g hg
      split
      · exact ⟨f, hf, hl⟩
      · rename_i hw
        by_cases hj : i = j
        · subst hj
          rw [hf] at hg; cases hg
          refine ⟨_, by simp [setFile]; rfl, ?_⟩
          intro hh; exact absurd (hl hh).1 hw
        · exact ⟨f, by simp [setFile, hj, hf], hl⟩
    · exact ⟨f, hf, hl⟩
  | trunc j =>
    simp only [step]; split
    · rename_i g hg
      by_cases hj : i = j
      · subst hj
        rw [hf] at hg; cases hg
        exact ⟨{ f with bytes := [], mtime := d.clock, ctime := d.clock }, by simp [setFile],
          fun hh => ⟨(hl hh).1, .inr rfl⟩⟩
      · exact ⟨f, by simp [setFile, hj, hf], hl⟩
    · exact ⟨f, hf, hl⟩
  | setMtime j t =>
    simp only [step]; split
    · rename_i g hg
      by_cases hj : i = j
      · subst hj
        rw [hf] at hg; cases hg
        exact ⟨{ f with mtime := t, ctime := d.clock }, by simp [setFile], hl⟩
      · exact ⟨f, by simp [setFile, hj, hf], hl⟩
    · exact ⟨f, hf, hl⟩
  | rename s t =>
    simp only [step]; split
    · rename_i j hp
      split
      · rename_i g hg
        by_cases hj : i = j
        · subst hj
          rw [hf] at hg; cases hg
          exact ⟨{ f with ctime := d.clock }, by simp [setFile], hl⟩
        · exact ⟨f, by simp [setFile, hj, hf], hl⟩
      · exact ⟨f, hf, hl⟩
    · exact ⟨f, hf, hl⟩
  | create j p c t =>
    simp only [step]; split
    · exact ⟨f, hf, hl⟩
    · rename_i hn
      have hj : i ≠ j := by intro e; subst e; rw [hf] at hn; cases hn
      exact ⟨f, by simp [setFile, hj, hf], hl⟩
  | unlink p => exact ⟨f, hf, hl⟩

/-- After the identity was read: same `ctime`, same bytes. Needs no lease, and no time to pass. -/
theorem kept_step (i c : Nat) (b : List Nat) (d : Disk) (h : Kept i c b d) (o : Op) : Kept i c b (step d o) := by
  obtain ⟨hc, f, hf, hk⟩ := h
  have hne : ¬ d.clock = c := by omega
  cases o with
  | openW j =>
    simp only [step]; split
    · rename_i g hg
      refine ⟨hc, ?_⟩
      by_cases hj : i = j
      · subst hj
        rw [hf] at hg; cases hg
        exact ⟨{ f with writers := f.writers + 1, lease := false }, by simp, hk⟩
      · exact ⟨f, by simp [hj, hf], hk⟩
    · exact ⟨hc, f, hf, hk⟩
  | closeW j =>
    simp only [step]; split
    · rename_i g hg
      refine ⟨hc, ?_⟩
      by_cases hj : i = j
      · subst hj
        rw [hf] at hg; cases hg
        exact ⟨{ f with writers := f.writers - 1 }, by simp, hk⟩
      · exact ⟨f, by simp [hj, hf], hk⟩
    · exact ⟨hc, f, hf, hk⟩
  | write j x =>
    simp only [step]; split
    · rename_i g hg
      split
      · exact ⟨hc, f, hf, hk⟩
      · refine ⟨by simp [setFile]; omega, ?_⟩
        by_cases hj : i = j
        · subst hj; exact ⟨_, by simp [setFile]; rfl, fun e => absurd e hne⟩
        · exact ⟨f, by simp [setFile, hj, hf], hk⟩
    · exact ⟨hc, f, hf, hk⟩
  | trunc j =>
    simp only [step]; split
    · rename_i g hg
      refine ⟨by simp [setFile]; omega, ?_⟩
      by_cases hj : i = j
      · subst hj; exact ⟨_, by simp [setFile]; rfl, fun e => absurd e hne⟩
      · exact ⟨f, by simp [setFile, hj, hf], hk⟩
    · exact ⟨hc, f, hf, hk⟩
  | setMtime j t =>
    simp only [step]; split
    · rename_i g hg
      refine ⟨by simp [setFile]; omega, ?_⟩
      by_cases hj : i = j
      · subst hj; exact ⟨_, by simp [setFile]; rfl, fun e => absurd e hne⟩
      · exact ⟨f, by simp [setFile, hj, hf], hk⟩
    · exact ⟨hc, f, hf, hk⟩
  | rename s t =>
    simp only [step]; split
    · rename_i j hp
      split
      · rename_i g hg
        refine ⟨by simp [setFile]; omega, ?_⟩
        by_cases hj : i = j
        · subst hj; exact ⟨_, by simp [setFile]; rfl, fun e => absurd e hne⟩
        · exact ⟨f, by simp [setFile, hj, hf], hk⟩
      · exact ⟨hc, f, hf, hk⟩
    · exact ⟨hc, f, hf, hk⟩
  | create j p x t =>
    simp only [step]; split
    · exact ⟨hc, f, hf, hk⟩
    · rename_i hn
      have hj : i ≠ j := by intro e; subst e; rw [hf] at hn; cases hn
      exact ⟨by simp [setFile]; omega, f, by simp [setFile, hj, hf], hk⟩
  | unlink p => exact ⟨hc, f, hf, hk⟩

theorem run_keeps (P : Disk → Prop) (hs : ∀ d, P d → ∀ o, P (step d o)) (ops : List Op) (d : Disk) (h : P d) :
    P (run d ops) := by
  induction ops generalizing d with
  | nil => exact h
  | cons o os ih => exact ih _ (hs d h o)

/-- `ReadLease::take`: refused while there is a writer (A1). -/
def takeLease (d : Disk) (i : Nat) : Option Disk :=
  (d.file i).bind fun f => if f.writers = 0 then
    some { d with file := fun j => if j = i then some { f with lease := true } else d.file j } else none

/-- `ReadLease::identity`: through the descriptor, so of the inode `i` whatever the path names now. `len` is the
length that was verified. (The code compares the `mtime` too.) -/
def leaseIdentity (d : Disk) (i len : Nat) : Option Identity :=
  (d.file i).bind fun f => if f.lease && f.bytes.length == len then some (ident i f) else none

/-- Staging and `publish_proven`: lease, others, verify against `blob`, others, rename, others,
read the identity and the lease. Returns the disk and the recorded identity. -/
def restore (d : Disk) (i tmp dest : Nat) (blob : List Nat) (o1 o2 o3 : List Op) : Option (Disk × Identity) :=
  (takeLease d i).bind fun d =>
  let d := run d o1
  (d.file i).bind fun f =>
  if f.bytes = blob then
    let d := run (step (run d o2) (.rename tmp dest)) o3
    (leaseIdentity d i blob.length).map fun id => (d, id)
  else none

/-- The bytes verified before the rename are those of the recorded identity, whatever ran in between. -/
theorem restore_kept (d d' : Disk) (i tmp dest : Nat) (blob : List Nat) (o1 o2 o3 : List Op) (id : Identity)
    (hs : Sane d) (h : restore d i tmp dest blob o1 o2 o3 = some (d', id)) :
    id.ino = i ∧ Kept i id.ctime blob d' := by
  unfold restore takeLease at h
  cases hf : d.file i with
  | none => simp [hf] at h
  | some f =>
    by_cases hw : f.writers = 0
    · simp only [hf, Option.bind_some, ite_eq_left hw] at h
      generalize hd0 : ({ d with file := fun j => if j = i then some { f with lease := true } else d.file j } : Disk) = d0 at h
      have s0 : Sane d0 := by
        subst hd0; intro j g hg
        by_cases hj : j = i
        · subst hj; simp at hg; subst hg; exact hs _ f hf
        · simp [hj] at hg; exact hs j g hg
      have l0 : Leased i f.bytes d0 := by subst hd0; exact ⟨{ f with lease := true }, by simp, fun _ => ⟨hw, .inl rfl⟩⟩
      have l1 := run_keeps _ (leased_step i f.bytes) o1 d0 l0
      have s1 := run_keeps _ sane_step o1 d0 s0
      -- With the lease whole at the end, the bytes verified are those leased.
      cases hg : (run d0 o1).file i with
      | none => rw [hg] at h; simp at h
      | some g =>
        rw [hg] at h; simp only [Option.bind_some] at h
        split at h
        · rename_i hb
          have l1' : Leased i blob (run d0 o1) := by
            obtain ⟨g', hg', hl⟩ := l1
            rw [hg] at hg'; cases hg'
            exact ⟨g, hg, fun e => ⟨(hl e).1, .inl hb⟩⟩
          have l2 := run_keeps _ (leased_step i blob) o3 _
            (leased_step i blob _ (run_keeps _ (leased_step i blob) o2 _ l1') (.rename tmp dest))
          have s2 := run_keeps _ sane_step o3 _
            (sane_step _ (run_keeps _ sane_step o2 _ s1) (.rename tmp dest))
          generalize run (step (run (run d0 o1) o2) (.rename tmp dest)) o3 = e at h l2 s2
          obtain ⟨k, hk, hl⟩ := l2
          simp only [leaseIdentity, hk, Option.bind_some] at h
          split at h
          · rename_i hle
            simp only [Bool.and_eq_true, beq_iff_eq] at hle
            simp at h
            obtain ⟨rfl, rfl⟩ := h
            refine ⟨rfl, s2 i k hk, k, hk, fun _ => ?_⟩
            rcases (hl hle.1).2 with e | e
            · exact e
            · have : blob.length = 0 := by rw [← hle.2, e]; rfl
              rw [e, List.length_eq_zero_iff.mp this]
          · simp at h
        · simp at h
    · simp [hf, hw] at h

/-- Main theorem. Whenever `extern_id` finds the recorded identity at a path, at any later time and with no
need to wait, that path has the bytes of the blob. -/
theorem trusted_id_names_the_bytes (d d' : Disk) (i tmp dest : Nat) (blob : List Nat) (o1 o2 o3 later : List Op)
    (id : Identity) (hs : Sane d) (h : restore d i tmp dest blob o1 o2 o3 = some (d', id))
    (p : Nat) (ht : atPath (run d' later) p = some id) : bytesAt (run d' later) p = some blob := by
  obtain ⟨hi, hk⟩ := restore_kept d d' i tmp dest blob o1 o2 o3 id hs h
  obtain ⟨_, f, hf, hb⟩ := run_keeps _ (kept_step i id.ctime blob) later d' hk
  unfold atPath at ht
  cases hp : (run d' later).path p with
  | none => simp [hp] at ht
  | some j =>
    simp only [hp, Option.bind_some] at ht
    cases hj : (run d' later).file j with
    | none => simp [hj] at ht
    | some g =>
      simp only [hj, Option.map_some, Option.some.injEq] at ht
      have : j = i := by rw [← hi, ← ht]; rfl
      subst this
      rw [hf] at hj; cases hj
      have hc : f.ctime = id.ctime := by rw [← ht]; rfl
      simp [bytesAt, hp, hf, hb hc]

/-- And the id is used: undisturbed, a restore gives the identity `extern_id` then reads. -/
def start : Disk := ⟨fun j => if j = 1 then some ⟨[1, 2], 0, 0, 0, false⟩ else none, fun p => if p = 10 then some 1 else none, 5⟩

theorem start_sane : Sane start := by
  intro i f h
  by_cases hi : i = 1
  · subst hi; simp [start] at h; subst h; decide
  · simp [start, hi] at h

theorem undisturbed_restore_hits :
    (restore start 1 10 20 [1, 2] [] [] []).map (fun r => decide (atPath r.1 20 = some r.2)) = some true := by decide

/-! ## What each part is for -/

/-- Before this change the identity was read before the rename: no restored file ever had it again. -/
theorem identity_before_the_rename_never_hits :
    atPath (step start (.rename 10 20)) 20 ≠ atPath start 10 := by decide

/-- Without the lease: somebody writes between the last check and the rename and puts the date back. The
identity read after the rename is at the path, with other bytes than were verified. -/
theorem lease_needed :
    let d := run start [.openW 1, .write 1 [9, 9], .setMtime 1 0, .closeW 1, .rename 10 20]
    atPath d 20 = (d.file 1).map (ident 1) ∧ bytesAt d 20 ≠ bytesAt start 10 ∧ leaseIdentity d 1 2 = none := by decide

/-- A lease given while there is a writer proves nothing (the refusal in `takeLease`). -/
theorem no_writers_needed :
    let d := step start (.openW 1)
    let leased : Disk := { d with file := fun j => if j = 1 then (d.file 1).map ({ · with lease := true }) else none }
    takeLease d 1 = none ∧
    ((leaseIdentity (step leased (.write 1 [9, 9])) 1 2).isSome ∧ bytesAt (step leased (.write 1 [9, 9])) 10 ≠ bytesAt start 10) := by
  decide

/-- Without the length: an open for reading empties the file under a whole lease. Found by review; the first version
of the code had no such check and trusted the empty file. -/
theorem length_needed :
    ((takeLease start 1).map fun d =>
      let d := step (step d (.rename 10 20)) (.trunc 1)
      ((d.file 1).map (·.lease), leaseIdentity d 1 2, atPath d 20 = (d.file 1).map (ident 1) ∧ bytesAt d 20 = some []))
      = some (some true, none, True) := by
  simp [takeLease, start, step, setFile, leaseIdentity, atPath, bytesAt, ident]

/-- Without a file system that sees every write (tmpfs): other bytes, the same identity. -/
def silentWrite (d : Disk) (i : Nat) (b : List Nat) : Disk :=
  { d with file := fun j => if j = i then (d.file i).map ({ · with bytes := b }) else d.file j }

theorem silent_write_hides :
    atPath (silentWrite start 1 [9, 9]) 10 = atPath start 10 ∧ bytesAt (silentWrite start 1 [9, 9]) 10 ≠ bytesAt start 10 := by
  decide

/-- Without `ctime`: the same size and a restored `mtime` hide a change. -/
theorem ctime_needed :
    ∃ ops, let d := run start ops
      (atPath d 10).map (fun x => (x.ino, x.len, x.mtime)) = (atPath start 10).map (fun x => (x.ino, x.len, x.mtime)) ∧
      bytesAt d 10 ≠ bytesAt start 10 :=
  ⟨[.openW 1, .write 1 [9, 9], .setMtime 1 0, .closeW 1], by decide⟩

/-- Without A2 (`exact`): a file system whose clock did not tick gives the change the `ctime` of the stamp, and
then every field agrees. This is why an older kernel must hash again. -/
theorem new_ctime_needed :
    let f : File := ⟨[1, 2], 0, 4, 0, false⟩
    let g : File := ⟨[9, 9], 0, 4, 0, false⟩
    ident 1 f = ident 1 g ∧ f.bytes ≠ g.bytes := by decide

/-- Without `ino`: one change of two files stamped alike, one file put in the place of the other. Two files can
share a `ctime`, since A2 speaks of one file (`clock` is finer than the kernel here, so this disk is written out). -/
def twins : Disk := ⟨fun j => if j = 1 then some ⟨[1, 2], 0, 3, 0, false⟩ else if j = 2 then some ⟨[9, 9], 0, 3, 0, false⟩ else none,
  fun p => if p = 10 then some 1 else if p = 11 then some 2 else none, 5⟩

theorem ino_needed :
    (atPath twins 10).map (fun x => (x.len, x.mtime, x.ctime)) = (atPath twins 11).map (fun x => (x.len, x.mtime, x.ctime)) ∧
    bytesAt twins 10 ≠ bytesAt twins 11 := by decide

/-- Without `dev`: inode numbers are only unique on one device. -/
theorem dev_needed : ∃ a b : Nat × Identity × List Nat, a.1 ≠ b.1 ∧ a.2.1 = b.2.1 ∧ a.2.2 ≠ b.2.2 :=
  ⟨(1, ⟨1, 2, 0, 3⟩, [1, 2]), (2, ⟨1, 2, 0, 3⟩, [9, 9]), by decide⟩

/-- `len` and `mtime` are not needed under A2: the main theorem holds for a record of `ino` and `ctime` alone.
They stay as a second line where A2 is only nearly true (see the gaps above). -/
theorem len_and_mtime_are_spare (d d' : Disk) (i tmp dest : Nat) (blob : List Nat) (o1 o2 o3 later : List Op)
    (id : Identity) (hs : Sane d) (h : restore d i tmp dest blob o1 o2 o3 = some (d', id))
    (p : Nat) (now : Identity) (ht : atPath (run d' later) p = some now)
    (hi : now.ino = id.ino) (hc : now.ctime = id.ctime) : bytesAt (run d' later) p = some blob := by
  obtain ⟨hino, hk⟩ := restore_kept d d' i tmp dest blob o1 o2 o3 id hs h
  obtain ⟨_, f, hf, hb⟩ := run_keeps _ (kept_step i id.ctime blob) later d' hk
  unfold atPath at ht
  cases hp : (run d' later).path p with
  | none => simp [hp] at ht
  | some j =>
    simp only [hp, Option.bind_some] at ht
    cases hj : (run d' later).file j with
    | none => simp [hj] at ht
    | some g =>
      simp only [hj, Option.map_some, Option.some.injEq] at ht
      subst ht
      have : j = i := by rw [← hino, ← hi]; rfl
      subst this
      rw [hf] at hj; cases hj
      simp [bytesAt, hp, hf, hb hc]

#print axioms trusted_id_names_the_bytes
#print axioms len_and_mtime_are_spare
#print axioms lease_needed
#print axioms length_needed
#print axioms silent_write_hides
#print axioms ctime_needed

end RestoreIdentity
