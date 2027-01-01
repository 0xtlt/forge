/-
The function cache with debug information.

Rust: `crates/forge-ir/src/body_cache.rs` (`BodyKey`, `key_with_state`,
`record*`, `restore*`), `crates/forge-ir/src/wire.rs` (`LocTable`,
`Writer::positional`) and `CompiledFunction::map_locs` in
`crates/forge-codegen/src/isa.rs`. It extends an earlier proof that is not in this repository
(symbols without IDs) with what debug information adds.

## Model

A source location is a number, 0 for "none" (`Function::locs`,
`forge_ir::pack_loc`: file number, line and column). A body, before or after
a phase, is a list of rows: an item (free of symbols, or naming one) and a
location. That stands for a `Function` (an instruction and its entry of
`locs`) and for a `CompiledFunction` (a relocation or a row of its line
table `lines`).

A module (`Mod`) has for every symbol its declaration, as in the earlier proof, and the
debug variables of the function at hand (`DebugVar`: name, line, stack slot).

* `locTable` is `LocTable::new`: the distinct locations in order of first
  use, with its shortcut for an instruction at the location of the one before.
* `position` is `LocTable::position` (from 1, 0 stays 0), `locAt` is
  `LocTable::loc`.
* `key` is the input of the digest: the body with symbols and locations as
  positions, the declarations, and the slots of the debug variables. It has
  no location, no variable name and no line in it.
* `save` is what `record` stores, `restore` what a hit gives.

## Proved

1. `restore_eq_fresh`: if a phase obeys the rule (`Commutes`) and the keys are
   equal, the restored function, with its locations, is the freshly compiled
   one. `rows_eq_fresh`: so are file, line and column after looking them up in
   the current module's file table.
2. `key_moved`: moving lines and renumbering files keeps the key.
   `raw_key_changes`: with the locations as they are it changes.
3. `locTable_eq_uses`, `locTable_nodup`, `locTable_covers`: the table
   `LocTable::new` builds is what 1 asks for.
4. Every debug input of the key is needed, and so is the rule:
   `without_sharing_breaks` (which rows share a location left out of the key),
   `without_slots_breaks` (the variables' slots left out),
   `without_mapping_breaks` (the saved result keeps its old locations),
   `order_of_locations_breaks` (a phase that orders two locations).

## Gaps between model and code

* That the Rust phases obey `Commutes` is an assumption. It was checked by
  reading every use of `locs`, `inst_locs`, `call_locs` and `lines`, and is
  tested by `crates/forge/tests/stable_keys.rs`.
* BLAKE3 has no collisions, and the wire format and bincode decode to what was
  encoded: assumptions.
* `Function::debug_slot_map`, `debug_slots` and `debug_slot_ranges` hold no
  symbol and no location: here they are part of the items.
* The symbol table is any list that covers the body (the earlier proof shows that of the
  one Rust builds). Summaries (`facts`) and passes known clean (`state`) are
  not modelled; they are in the key as they are.
* The object writer and the inliner are not cached and not modelled.
-/

namespace DebugBodyCache

variable {S I R : Type} [DecidableEq S]

/-! ### Modules and bodies -/

structure Decl (S R : Type) where
  rest : R
  targets : List S

def Decl.shape {T : Type} (f : S → T) (d : Decl S R) : R × List T := (d.rest, d.targets.map f)

structure DebugVar where
  name : String
  line : Nat
  slot : Option Nat
deriving DecidableEq

structure Mod (S R : Type) where
  decl : S → Decl S R
  vars : List DebugVar

/-- What code generation reads of the variables. -/
def Mod.slots (m : Mod S R) : List (Option Nat) := m.vars.map (·.slot)

inductive Item (I S : Type) where
  | plain (i : I)
  | sym (s : S)
deriving DecidableEq

def Item.map {T : Type} (f : S → T) : Item I S → Item I T
  | .plain i => .plain i
  | .sym s => .sym (f s)

def Item.syms : Item I S → List S
  | .plain _ => []
  | .sym s => [s]

/-- Rows of an item and a location. -/
abbrev Body (I S : Type) := List (Item I S × Nat)

def syms (b : Body I S) : List S := b.flatMap (·.1.syms)
def locs (b : Body I S) : List Nat := b.map (·.2)

/-- Symbols by `f`, locations by `g`. -/
def rename {T : Type} (f : S → T) (g : Nat → Nat) (b : Body I S) : Body I T := b.map fun r => (r.1.map f, g r.2)

omit [DecidableEq S] in
theorem rename_rename {T U : Type} (f : S → T) (f' : T → U) (g g' : Nat → Nat) (b : Body I S) :
    rename f' g' (rename f g b) = rename (f' ∘ f) (g' ∘ g) b := by
  simp only [rename, List.map_map]
  apply List.map_congr_left
  intro r _
  rcases r with ⟨x, l⟩
  cases x <;> rfl

omit [DecidableEq S] in
theorem rename_id (f : S → S) (g : Nat → Nat) (b : Body I S) (hf : ∀ s, s ∈ syms b → f s = s)
    (hg : ∀ l, l ∈ locs b → g l = l) : rename f g b = b := by
  simp only [rename]
  conv => rhs; rw [← List.map_id b]
  apply List.map_congr_left
  intro r hr
  have h2 : g r.2 = r.2 := hg _ (List.mem_map.mpr ⟨r, hr, rfl⟩)
  have h1 : r.1.map f = r.1 := by
    cases h : r.1 with
    | plain i => rfl
    | sym s =>
      have : f s = s := hf s (List.mem_flatMap.mpr ⟨r, hr, by simp [h, Item.syms]⟩)
      simp [Item.map, this]
  simp [h1, h2]

/-! ### Positions of symbols (as in the earlier proof) -/

def place (t : List S) (s : S) : Nat := t.idxOf s
def at' (dflt : S) (t : List S) (i : Nat) : S := t.getD i dflt

theorem at_place (dflt : S) (t : List S) (s : S) (h : s ∈ t) : at' dflt t (place t s) = s := by
  have hl : t.idxOf s < t.length := List.idxOf_lt_length_iff.mpr h
  simp [at', place, List.getD, List.getElem?_eq_getElem hl, List.getElem_idxOf]

/-! ### Positions of locations -/

/-- `LocTable::position`. -/
def position (t : List Nat) (l : Nat) : Nat := if l = 0 then 0 else t.idxOf l + 1

/-- `LocTable::loc`. -/
def locAt (t : List Nat) : Nat → Nat
  | 0 => 0
  | i + 1 => t.getD i 0

theorem locAt_position (t : List Nat) (l : Nat) (h : l = 0 ∨ l ∈ t) : locAt t (position t l) = l := by
  unfold position
  by_cases h0 : l = 0
  · simp [h0, locAt]
  · have hm : l ∈ t := h.resolve_left h0
    have hl : t.idxOf l < t.length := List.idxOf_lt_length_iff.mpr hm
    simp [h0, locAt, List.getD, List.getElem?_eq_getElem hl, List.getElem_idxOf]

/-! ### Keys -/

/-- The digest's input. -/
def key (t : List S) (tl : List Nat) (m : Mod S R) (b : Body I S) :
    Body I Nat × List (R × List Nat) × List (Option Nat) :=
  (rename (place t) (position tl) b, t.map (fun s => (m.decl s).shape (place t)), m.slots)

/-- The tables cover a body: its symbols and those its data name, and its
locations. -/
structure Covers (t : List S) (tl : List Nat) (m : Mod S R) (b : Body I S) : Prop where
  body : ∀ s, s ∈ syms b → s ∈ t
  closed : ∀ s, s ∈ t → ∀ r, r ∈ (m.decl s).targets → r ∈ t
  locs : ∀ l, l ∈ locs b → l = 0 ∨ l ∈ tl

/-- A renaming of locations a phase cannot tell from the identity: it keeps
"none" and keeps two locations of the body apart. -/
structure Moves (g : Nat → Nat) (tl : List Nat) : Prop where
  none : g 0 = 0
  some : ∀ x, x ∈ tl → g x ≠ 0
  inj : ∀ x, x ∈ tl → ∀ y, y ∈ tl → g x = g y → x = y

/-- `m'` declares the renamed symbols as `m` does the originals, and its
variables have the same slots (their names and lines may differ). -/
structure Agree (f : S → S) (t : List S) (m m' : Mod S R) : Prop where
  decls : ∀ s, s ∈ t → (m'.decl (f s)).shape id = (m.decl s).shape f
  slots : m'.slots = m.slots

/-- The rule of `BodyKey`: on a body whose symbols and locations were renamed
apart, a phase gives the renamed result. -/
def Commutes (P : Mod S R → Body I S → Body I S) : Prop :=
  ∀ (f : S → S) (g : Nat → Nat) (t : List S) (tl : List Nat) (m m' : Mod S R) (b : Body I S), Covers t tl m b →
    (∀ x, x ∈ t → ∀ y, y ∈ t → f x = f y → x = y) → Moves g tl → Agree f t m m' →
    P m' (rename f g b) = rename f g (P m b)

def save (t : List S) (tl : List Nat) (out : Body I S) : Body I Nat := rename (place t) (position tl) out

def restore (dflt : S) (t : List S) (tl : List Nat) (saved : Body I Nat) : Body I S := rename (at' dflt t) (locAt tl) saved

omit [DecidableEq S] in
theorem map_eq_get {A B : Type} (f g : A → B) (dflt : A) (t t' : List A) (h : t.map f = t'.map g) (i : Nat) (hi : i < t.length) :
    f (t.getD i dflt) = g (t'.getD i dflt) := by
  have hl : t.length = t'.length := by simpa using congrArg List.length h
  have hi' : i < t'.length := hl ▸ hi
  have := congrArg (fun l => l[i]?) h
  simpa [List.getElem?_map, List.getElem?_eq_getElem hi, List.getElem?_eq_getElem hi', List.getD] using this

/-- A table with nothing but what the body has. -/
def Tight (tl : List Nat) (b : Body I S) : Prop := ∀ l, l ∈ tl → l ≠ 0 ∧ l ∈ locs b

omit [DecidableEq S] in
theorem locs_rename {T : Type} (f : S → T) (g : Nat → Nat) (b : Body I S) : locs (rename f g b) = (locs b).map g := by
  simp [locs, rename, List.map_map, Function.comp_def]

/-- Equal keys: the location of one body goes to a location the other has, at
the same position. -/
theorem locs_match (b b' : Body I S) (t t' : List S) (tl tl' : List Nat)
    (tight : Tight tl b) (cov' : ∀ l, l ∈ locs b' → l = 0 ∨ l ∈ tl')
    (hb : rename (place t) (position tl) b = rename (place t') (position tl') b') (l : Nat) (h : l ∈ tl) :
    ∃ l', l' ∈ tl' ∧ l' ≠ 0 ∧ position tl' l' = position tl l := by
  have e := congrArg locs hb
  rw [locs_rename, locs_rename] at e
  have hm : position tl l ∈ (locs b').map (position tl') := e ▸ List.mem_map.mpr ⟨l, (tight l h).2, rfl⟩
  obtain ⟨l', hl', hp⟩ := List.mem_map.mp hm
  have hne : l' ≠ 0 := by
    intro h0
    rw [h0] at hp
    simp [position, (tight l h).1] at hp
  exact ⟨l', (cov' l' hl').resolve_left hne, hne, hp⟩

/-- **A restored function, with its locations, is a fresh one.** -/
theorem restore_eq_fresh (dflt : S) (P : Mod S R → Body I S → Body I S) (commutes : Commutes P)
    (m m' : Mod S R) (b b' : Body I S) (t t' : List S) (tl tl' : List Nat) (nodup' : t'.Nodup)
    (cov : Covers t tl m b) (cov' : Covers t' tl' m' b') (tight : Tight tl b)
    (same : key t tl m b = key t' tl' m' b') :
    restore dflt t' tl' (save t tl (P m b)) = P m' b' := by
  obtain ⟨hb, hrest⟩ := Prod.mk.inj same
  obtain ⟨hd, hslots⟩ := Prod.mk.inj hrest
  have hl : t.length = t'.length := by simpa using congrArg List.length hd
  let f : S → S := fun s => at' dflt t' (place t s)
  let g : Nat → Nat := fun l => locAt tl' (position tl l)
  have lt : ∀ s, s ∈ t → place t s < t'.length := fun s h => hl ▸ List.idxOf_lt_length_iff.mpr h
  have fe : ∀ s (h : s ∈ t), f s = t'[place t s]'(lt s h) := by
    intro s h
    simp only [f, at', List.getD, List.getElem?_eq_getElem (lt s h), Option.getD_some]
  have mem : ∀ s, s ∈ t → f s ∈ t' := fun s h => fe s h ▸ List.getElem_mem (lt s h)
  have pf : ∀ s, s ∈ t → place t' (f s) = place t s := by
    intro s h
    rw [fe s h]
    exact nodup'.idxOf_getElem _ (lt s h)
  have inj : ∀ x, x ∈ t → ∀ y, y ∈ t → f x = f y → x = y := by
    intro x hx y hy e
    rw [← at_place x t x hx, ← pf x hx, e, pf y hy, at_place x t y hy]
  -- Each location has one at its position in the other table.
  have gp : ∀ l, l ∈ tl → g l ≠ 0 ∧ position tl' (g l) = position tl l := by
    intro l h
    obtain ⟨l', hm, hne, hp⟩ := locs_match b b' t t' tl tl' tight cov'.locs hb l h
    have : g l = l' := by
      show locAt tl' (position tl l) = l'
      rw [← hp]
      exact locAt_position tl' l' (Or.inr hm)
    exact ⟨this ▸ hne, this ▸ hp⟩
  have moves : Moves g tl := by
    refine ⟨by simp [g, position, locAt], fun x hx => (gp x hx).1, ?_⟩
    intro x hx y hy e
    rw [← locAt_position tl x (Or.inr hx), ← (gp x hx).2, e, (gp y hy).2, locAt_position tl y (Or.inr hy)]
  have body : b' = rename f g b := by
    have h1 : rename (at' dflt t') (locAt tl') (rename (place t') (position tl') b') = b' := by
      rw [rename_rename]
      exact rename_id _ _ b' (fun s hs => at_place dflt t' s (cov'.body s hs)) (fun l h => locAt_position tl' l (cov'.locs l h))
    rw [← h1, ← hb, rename_rename]
    rfl
  have agree : Agree f t m m' := by
    refine ⟨?_, hslots.symm⟩
    intro s hs
    have hi : place t s < t.length := List.idxOf_lt_length_iff.mpr hs
    have h := map_eq_get _ _ dflt t t' hd (place t s) hi
    have hs' : t.getD (place t s) dflt = s := at_place dflt t s hs
    have hf : t'.getD (place t s) dflt = f s := rfl
    rw [hs', hf] at h
    simp only [Decl.shape, Prod.mk.injEq] at h ⊢
    refine ⟨h.1.symm, ?_⟩
    have back : ((m'.decl (f s)).targets.map (place t')).map (at' dflt t') = (m'.decl (f s)).targets := by
      rw [List.map_map]
      conv => rhs; rw [← List.map_id (m'.decl (f s)).targets]
      apply List.map_congr_left
      intro r hr
      exact at_place dflt t' r (cov'.closed (f s) (mem s hs) r hr)
    rw [List.map_id, ← back, ← h.2, List.map_map]
    rfl
  rw [body, commutes f g t tl m m' b cov inj moves agree]
  simp only [restore, save, rename_rename]
  rfl

/-- The same of what a debugger sees: `look` is the current module's file
table with `unpack_loc`. -/
theorem rows_eq_fresh (dflt : S) (P : Mod S R → Body I S → Body I S) (commutes : Commutes P)
    (m m' : Mod S R) (b b' : Body I S) (t t' : List S) (tl tl' : List Nat) (nodup' : t'.Nodup)
    (cov : Covers t tl m b) (cov' : Covers t' tl' m' b') (tight : Tight tl b)
    (same : key t tl m b = key t' tl' m' b') (look : Nat → Option (String × Nat × Nat)) :
    (locs (restore dflt t' tl' (save t tl (P m b)))).map look = (locs (P m' b')).map look := by
  rw [restore_eq_fresh dflt P commutes m m' b b' t t' tl tl' nodup' cov cov' tight same]

/-! ### The table of locations -/

def add (t : List Nat) (l : Nat) : List Nat := if l ∈ t then t else t ++ [l]

/-- `LocTable::new`: `last` is the location of the instruction before. -/
def build : Nat → List Nat → List Nat → List Nat
  | _, t, [] => t
  | last, t, l :: ls => if l = 0 ∨ l = last then build last t ls else build l (add t l) ls

def locTable (ls : List Nat) : List Nat := build 0 [] ls

/-- The same without the shortcut. -/
def uses (t : List Nat) (ls : List Nat) : List Nat := (ls.filter (· ≠ 0)).foldl add t

theorem build_eq (ls : List Nat) (last : Nat) (t : List Nat) (h : last = 0 ∨ last ∈ t) : build last t ls = uses t ls := by
  induction ls generalizing last t with
  | nil => rfl
  | cons l ls ih =>
    unfold build
    by_cases h0 : l = 0
    · simp only [h0, true_or, ite_true]
      rw [ih last t h]
      simp [uses]
    · by_cases hl : l = last
      · have hm : l ∈ t := by rw [hl]; exact h.resolve_left (hl ▸ h0)
        rw [ite_eq_left (Or.inr hl), ih last t h]
        simp [uses, h0, add, hm]
      · rw [ite_eq_right (by simp [h0, hl]), ih l (add t l) (Or.inr (by unfold add; split <;> simp_all))]
        simp [uses, h0]

/-- The shortcut changes nothing. -/
theorem locTable_eq_uses (ls : List Nat) : locTable ls = uses [] ls := build_eq ls 0 [] (Or.inl rfl)

theorem mem_foldl_add (ls t : List Nat) (x : Nat) : x ∈ ls.foldl add t ↔ x ∈ t ∨ x ∈ ls := by
  induction ls generalizing t with
  | nil => simp
  | cons l ls ih =>
    rw [List.foldl_cons, ih]
    unfold add
    by_cases h : l ∈ t
    · simp only [h, ite_true, List.mem_cons]
      constructor
      · rintro (h' | h'); exact .inl h'; exact .inr (.inr h')
      · rintro (h' | rfl | h'); exact .inl h'; exact .inl h; exact .inr h'
    · simp [h, or_assoc]

theorem mem_locTable (ls : List Nat) (x : Nat) : x ∈ locTable ls ↔ x ≠ 0 ∧ x ∈ ls := by
  rw [locTable_eq_uses, uses, mem_foldl_add]
  simp [and_comm]

theorem foldl_add_nodup (ls t : List Nat) (h : t.Nodup) : (ls.foldl add t).Nodup := by
  induction ls generalizing t with
  | nil => exact h
  | cons l ls ih =>
    apply ih
    unfold add
    split
    · exact h
    · rename_i hl
      rw [List.nodup_append]
      exact ⟨h, by simp, fun a ha b hb e => hl (List.mem_singleton.mp hb ▸ e ▸ ha)⟩

/-- No location is in the table twice: the map from locations to positions in
Rust and this list say the same. -/
theorem locTable_nodup (ls : List Nat) : (locTable ls).Nodup := by
  rw [locTable_eq_uses]
  exact foldl_add_nodup _ _ List.nodup_nil

omit [DecidableEq S] in
/-- What `restore_eq_fresh` asks of the table of locations. -/
theorem locTable_covers (b : Body I S) :
    (∀ l, l ∈ locs b → l = 0 ∨ l ∈ locTable (locs b)) ∧ Tight (locTable (locs b)) b := by
  refine ⟨fun l h => ?_, fun l h => (mem_locTable _ _).mp h⟩
  by_cases h0 : l = 0
  · exact .inl h0
  · exact .inr ((mem_locTable _ _).mpr ⟨h0, h⟩)

/-! ### Moved lines keep the key -/

theorem foldl_add_map (g : Nat → Nat) (ls t : List Nat) (inj : ∀ x, x ∈ t ++ ls → ∀ y, y ∈ t ++ ls → g x = g y → x = y) :
    (ls.map g).foldl add (t.map g) = (ls.foldl add t).map g := by
  induction ls generalizing t with
  | nil => rfl
  | cons l ls ih =>
    have hadd : add (t.map g) (g l) = (add t l).map g := by
      have iff : g l ∈ t.map g ↔ l ∈ t := by
        constructor
        · intro h
          obtain ⟨x, hx, e⟩ := List.mem_map.mp h
          exact inj x (by simp [hx]) l (by simp) e ▸ hx
        · exact fun h => List.mem_map.mpr ⟨l, h, rfl⟩
      unfold add
      by_cases h : l ∈ t
      · rw [ite_eq_left h, ite_eq_left (iff.mpr h)]
      · rw [ite_eq_right h, ite_eq_right (fun h' => h (iff.mp h'))]; simp
    rw [List.map_cons, List.foldl_cons, List.foldl_cons, hadd]
    apply ih
    have sub : ∀ x, x ∈ add t l ++ ls → x ∈ t ++ l :: ls := by
      intro x hx
      unfold add at hx
      split at hx <;> simp_all
      rcases hx with h | h <;> simp [h]
    exact fun x hx y hy => inj x (sub x hx) y (sub y hy)

/-- Lines that move and files that get another number (`g` keeps the
locations of the body apart, and none of them becomes "none") leave the key of
a function alone, as do other names and lines of its variables. -/
theorem key_moved (t : List S) (m m' : Mod S R) (b : Body I S) (g : Nat → Nat)
    (moves : Moves g (locTable (locs b))) (decls : m'.decl = m.decl) (slots : m'.slots = m.slots) :
    key t (locTable (locs (rename id g b))) m' (rename id g b) = key t (locTable (locs b)) m b := by
  have inj0 : ∀ x, x ∈ locs b → ∀ y, y ∈ locs b → g x = g y → x = y := by
    intro x hx y hy e
    by_cases x0 : x = 0 <;> by_cases y0 : y = 0
    · rw [x0, y0]
    · exact absurd (by rw [← e, x0, moves.none]) (moves.some y ((mem_locTable _ _).mpr ⟨y0, hy⟩))
    · exact absurd (by rw [e, y0, moves.none]) (moves.some x ((mem_locTable _ _).mpr ⟨x0, hx⟩))
    · exact moves.inj x ((mem_locTable _ _).mpr ⟨x0, hx⟩) y ((mem_locTable _ _).mpr ⟨y0, hy⟩) e
  have filt : ∀ ls : List Nat, (∀ x, x ∈ ls → x ∈ locs b) → (ls.map g).filter (· ≠ 0) = (ls.filter (· ≠ 0)).map g := by
    intro ls h
    induction ls with
    | nil => rfl
    | cons l ls ih =>
      have ih := ih (fun x hx => h x (List.mem_cons_of_mem _ hx))
      by_cases h0 : l = 0
      · subst h0; simpa [moves.none] using ih
      · have : g l ≠ 0 := moves.some l ((mem_locTable _ _).mpr ⟨h0, h l (by simp)⟩)
        simpa [h0, this] using ih
  have table : locTable (locs (rename id g b)) = (locTable (locs b)).map g := by
    rw [locs_rename, locTable_eq_uses, locTable_eq_uses, uses, uses, filt _ (fun _ h => h)]
    refine foldl_add_map g _ [] ?_
    simp only [List.nil_append]
    exact fun x hx y hy => inj0 x (List.mem_filter.mp hx).1 y (List.mem_filter.mp hy).1
  have idx : ∀ (tl : List Nat) (l : Nat), l ∈ tl → (∀ x, x ∈ tl → ∀ y, y ∈ tl → g x = g y → x = y) →
      (tl.map g).idxOf (g l) = tl.idxOf l := by
    intro tl l h inj
    induction tl with
    | nil => cases h
    | cons x tl ih =>
      rw [List.map_cons, List.idxOf_cons, List.idxOf_cons]
      by_cases hx : x = l
      · subst hx; simp
      · have hg : g x ≠ g l := fun e => hx (inj x (by simp) l h e)
        have hl : l ∈ tl := by cases h with
          | head => exact absurd rfl hx
          | tail _ h => exact h
        simp [hx, hg, ih hl (fun a ha c hc => inj a (List.mem_cons_of_mem _ ha) c (List.mem_cons_of_mem _ hc))]
  simp only [key, decls, slots, Prod.mk.injEq, and_true]
  rw [rename_rename, table]
  simp only [rename]
  apply List.map_congr_left
  intro r hr
  have hl : r.2 ∈ locs b := List.mem_map.mpr ⟨r, hr, rfl⟩
  have : position ((locTable (locs b)).map g) (g r.2) = position (locTable (locs b)) r.2 := by
    unfold position
    by_cases h0 : r.2 = 0
    · simp [h0, moves.none]
    · have hm := (mem_locTable _ _).mpr ⟨h0, hl⟩
      simp [h0, moves.some _ hm, idx _ _ hm moves.inj]
  simp [Function.comp, this]

/-! ### What goes wrong without each part

Items are numbers, there are no symbols and no declarations to speak of. -/

section Needed

def none' : Mod Unit Unit := { decl := fun _ => ⟨(), []⟩, vars := [] }
def at₁ (l : List Nat) : Body Nat Unit := l.map fun x => (.plain 0, x)

/-- Code generation's line table (`line_row`): a row where the location
changes. -/
def rows : Nat → Body Nat Unit → Body Nat Unit
  | _, [] => []
  | cur, r :: b => if r.2 = 0 ∨ r.2 = cur then rows cur b else r :: rows r.2 b

def lineTable (_ : Mod Unit Unit) (b : Body Nat Unit) : Body Nat Unit := rows 0 b

/-- The locations as they are: one more line above the function is another
key. -/
theorem raw_key_changes : at₁ [10, 11] ≠ rename id (· + 1) (at₁ [10, 11]) := by decide

/-- A key that leaves out the locations altogether: two instructions that
shared a line and two that do not have the same one, and the line table of one
is not the other's. -/
theorem without_sharing_breaks :
    ∃ b b' : Body Nat Unit, b.map (·.1) = b'.map (·.1) ∧
      restore () [] (locTable (locs b')) (save [] (locTable (locs b)) (lineTable none' b)) ≠ lineTable none' b' :=
  ⟨at₁ [10, 10], at₁ [10, 11], by decide, by decide⟩

/-- The saved result with its locations as they were: equal keys, old lines. -/
theorem without_mapping_breaks :
    ∃ b b' : Body Nat Unit, key [] (locTable (locs b)) none' b = key [] (locTable (locs b')) none' b' ∧
      lineTable none' b ≠ lineTable none' b' :=
  ⟨at₁ [10, 11], at₁ [11, 12], by decide, by decide⟩

/-- `stack_slots`: a slot that holds a debug variable shares its frame space
with no other, here written as a 1 per pinned slot. -/
def pins (m : Mod Unit Unit) (b : Body Nat Unit) : Body Nat Unit :=
  b.zipIdx.map fun (r, i) => (.plain (if some i ∈ m.slots then 1 else 0), r.2)

/-- A key without the slots of the variables. -/
theorem without_slots_breaks :
    ∃ (m m' : Mod Unit Unit) (b : Body Nat Unit),
      (key [] (locTable (locs b)) m b).1 = (key [] (locTable (locs b)) m' b).1 ∧
      (key [] (locTable (locs b)) m b).2.1 = (key [] (locTable (locs b)) m' b).2.1 ∧
      restore () [] (locTable (locs b)) (save [] (locTable (locs b)) (pins m b)) ≠ pins m' b :=
  ⟨none', { none' with vars := [⟨"x", 3, some 0⟩] }, at₁ [10, 11], by decide, by decide, by decide⟩

/-- A phase that breaks the rule: it takes the smaller of two locations. -/
def smallest (_ : Mod Unit Unit) (b : Body Nat Unit) : Body Nat Unit :=
  at₁ [(locs b).foldl min 1000]

/-- Its result is wrong under equal keys: the lines of a function can change
places, or its files their numbers. -/
theorem order_of_locations_breaks :
    ∃ b b' : Body Nat Unit, key [] (locTable (locs b)) none' b = key [] (locTable (locs b')) none' b' ∧
      restore () [] (locTable (locs b')) (save [] (locTable (locs b)) (smallest none' b)) ≠ smallest none' b' :=
  ⟨at₁ [10, 20], at₁ [20, 10], by decide, by decide⟩

/-- The rule is not empty: the line table obeys it. -/
theorem lineTable_commutes : Commutes lineTable := by
  intro f g t tl m m' b cov _ moves _
  have step : ∀ (b : Body Nat Unit) (cur : Nat), (∀ l, l ∈ locs b → l = 0 ∨ l ∈ tl) → (cur = 0 ∨ cur ∈ tl) →
      rows (g cur) (rename f g b) = rename f g (rows cur b) := by
    intro b
    induction b with
    | nil => intros; rfl
    | cons r b ih =>
      intro cur hb hc
      have hr := hb r.2 (by simp [locs])
      have hb' : ∀ l, l ∈ locs b → l = 0 ∨ l ∈ tl := fun l h => hb l (by simp only [locs, List.map_cons, List.mem_cons] at h ⊢; exact .inr h)
      have z : ∀ x, (x = 0 ∨ x ∈ tl) → (g x = 0 ↔ x = 0) := fun x hx =>
        ⟨fun h => hx.elim id (fun hm => absurd h (moves.some x hm)), fun h => h ▸ moves.none⟩
      have e : g r.2 = g cur ↔ r.2 = cur := by
        refine ⟨fun h => ?_, fun h => h ▸ rfl⟩
        rcases hr with h0 | h1 <;> rcases hc with c0 | c1
        · rw [h0, c0]
        · rw [h0, moves.none] at h; exact absurd h.symm (moves.some cur c1)
        · rw [c0, moves.none] at h; exact absurd h (moves.some _ h1)
        · exact moves.inj _ h1 _ c1 h
      show rows (g cur) ((r.1.map f, g r.2) :: rename f g b) = _
      unfold rows
      by_cases h : r.2 = 0 ∨ r.2 = cur
      · rw [ite_eq_left (by simpa [z _ hr, e] using h), ite_eq_left h]
        exact ih cur hb' hc
      · rw [ite_eq_right (by simpa [z _ hr, e] using h), ite_eq_right h, ih r.2 hb' hr]
        rfl
  have := step b 0 cov.locs (.inl rfl)
  rw [moves.none] at this
  exact this

end Needed

#print axioms restore_eq_fresh
#print axioms rows_eq_fresh
#print axioms key_moved
#print axioms locTable_eq_uses
#print axioms locTable_nodup
#print axioms locTable_covers
#print axioms without_sharing_breaks
#print axioms without_mapping_breaks
#print axioms without_slots_breaks
#print axioms order_of_locations_breaks
#print axioms lineTable_commutes

end DebugBodyCache
