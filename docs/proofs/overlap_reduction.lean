/-
  Forge loop vectorizer: the last `n` iterations of a reduction as two overlapping vectors.
  Lean 4.37.1 core only: no Mathlib, no sorry, no custom axioms, no native_decide.

  Patch: `overlap_tiers` in `crates/forge-opt/src/vectorize.rs`. With fewer than `2 * t` and at
  least `t` elements left, it reads the vectors `x[0 .. t)` and `x[n - t .. n)` instead of looping.
  Elements that both read are folded twice, in lane order rather than in loop order.

  §1 An associative, commutative, idempotent operation only depends on which elements are folded.
  §2 The two vectors read every element, and nothing but elements of the loop.
  §3 The reduction that the pass emits equals the loop's (`Red`: and/or/min/max).
  §4 The "any lane nonzero" form (`ZeroRed`).
  §5 The guards: each tier is entered with fewer than `2 * t` elements left.
  §6 The operations satisfy §1, and addition and xor (which the pass rejects) do not.
  §7 `regroup_reductions`: an accumulator updated by several operations in a row can be updated by
     one, with the terms combined first. This needs no idempotence, so sums qualify too.
-/
namespace OverlapReduction

-- §1. Folding as a least upper bound -----------------------------------------------------------

structure ACI {α : Type} (op : α → α → α) : Prop where
  assoc : ∀ a b c, op (op a b) c = op a (op b c)
  comm : ∀ a b, op a b = op b a
  idem : ∀ a, op a a = a

variable {α : Type} {op : α → α → α}

/-- `a` is absorbed by `b`. -/
def Le (op : α → α → α) (a b : α) : Prop := op a b = b

theorem Le.refl (h : ACI op) (a : α) : Le op a a := h.idem a

theorem Le.trans (h : ACI op) {a b c : α} (x : Le op a b) (y : Le op b c) : Le op a c := by
  unfold Le at *
  rw [← y, ← h.assoc, x]

theorem Le.antisymm (h : ACI op) {a b : α} (x : Le op a b) (y : Le op b a) : a = b := by
  unfold Le at *
  rw [← y, h.comm, x]

theorem le_left (h : ACI op) (a b : α) : Le op a (op a b) := by
  unfold Le; rw [← h.assoc, h.idem]

theorem le_right (h : ACI op) (a b : α) : Le op b (op a b) := by
  rw [h.comm]; exact le_left h b a

theorem op_le (h : ACI op) {a b c : α} (x : Le op a c) (y : Le op b c) : Le op (op a b) c := by
  unfold Le at *; rw [h.assoc, y, x]

/-- `s` is the least upper bound of the elements satisfying `P`. -/
def Lub (op : α → α → α) (P : α → Prop) (s : α) : Prop :=
  (∀ a, P a → Le op a s) ∧ ∀ u, (∀ a, P a → Le op a u) → Le op s u

theorem Lub.unique (h : ACI op) {P Q : α → Prop} {s t : α} (hs : Lub op P s) (ht : Lub op Q t)
    (pq : ∀ a, P a ↔ Q a) : s = t :=
  Le.antisymm h (hs.2 t fun a ha => ht.1 a ((pq a).1 ha)) (ht.2 s fun a ha => hs.1 a ((pq a).2 ha))

theorem foldl_lub (h : ACI op) : ∀ (l : List α) (r : α),
    Lub op (fun a => a = r ∨ a ∈ l) (l.foldl op r)
  | [], r => by
      refine ⟨fun a ha => ?_, fun u hu => hu r (Or.inl rfl)⟩
      rcases ha with rfl | ha
      · exact Le.refl h _
      · cases ha
  | b :: l, r => by
      have ih := foldl_lub h l (op r b)
      refine ⟨fun a ha => ?_, fun u hu => ?_⟩
      · rcases ha with rfl | ha
        · exact Le.trans h (le_left h _ b) (ih.1 _ (Or.inl rfl))
        · rcases List.mem_cons.1 ha with rfl | ha
          · exact Le.trans h (le_right h r _) (ih.1 _ (Or.inl rfl))
          · exact ih.1 a (Or.inr ha)
      · refine ih.2 u fun a ha => ?_
        rcases ha with rfl | ha
        · exact op_le h (hu r (Or.inl rfl)) (hu b (Or.inr (List.mem_cons_self ..)))
        · exact hu a (Or.inr (List.mem_cons_of_mem _ ha))

-- §2. Coverage ---------------------------------------------------------------------------------

/-- Lane `j` of the first part is element `j`; of the last part, element `n - t + j`. -/
theorem covers {n t i : Nat} (lo : t ≤ n) (hi : n ≤ 2 * t) (h : i < n) :
    ∃ j, j < t ∧ (i = j ∨ i = n - t + j) := by
  by_cases c : i < t
  · exact ⟨i, c, Or.inl rfl⟩
  · exact ⟨i - (n - t), by omega, Or.inr (by omega)⟩

/-- Every lane is an element that the loop reads too: the loads stay in bounds. -/
theorem in_bounds {n t j : Nat} (lo : t ≤ n) (h : j < t) : j < n ∧ n - t + j < n := by omega

/-- The address the pass computes for the last part, modulo the pointer width. -/
theorem last_address {w : Nat} (base : BitVec w) (n t j size : Nat) :
    base + BitVec.ofNat w ((n - t) * size) + BitVec.ofNat w (j * size)
      = base + BitVec.ofNat w ((n - t + j) * size) := by
  rw [BitVec.add_assoc, ← BitVec.ofNat_add, Nat.add_mul]

-- §3. Reductions -------------------------------------------------------------------------------

/-- The scalar loop over the `n` elements that are left, from the accumulator `r`. -/
def loop (op : α → α → α) (r : α) (x : Nat → α) (n : Nat) : α :=
  ((List.range n).map x).foldl op r

/-- Lane `j` after both parts, each accumulator lane starting as `r`. -/
def lane (op : α → α → α) (r : α) (x : Nat → α) (n t j : Nat) : α :=
  op (op r (x j)) (op r (x (n - t + j)))

/-- The horizontal reduction of the `t` lanes, in any order `js` that visits them all. -/
def tier (op : α → α → α) (r : α) (x : Nat → α) (n t : Nat) (j0 : Nat) (js : List Nat) : α :=
  (js.map (lane op r x n t)).foldl op (lane op r x n t j0)

theorem tier_eq_loop (h : ACI op) (r : α) (x : Nat → α) {n t : Nat} (lo : t ≤ n) (hi : n ≤ 2 * t)
    (j0 : Nat) (js : List Nat) (all : ∀ j, j < t ↔ j = j0 ∨ j ∈ js) :
    tier op r x n t j0 js = loop op r x n := by
  have hl := foldl_lub h ((List.range n).map x) r
  have ht := foldl_lub h (js.map (lane op r x n t)) (lane op r x n t j0)
  refine Le.antisymm h (ht.2 _ fun a ha => ?_) (hl.2 _ fun a ha => ?_)
  · -- Every lane folds `r` and two elements of the loop.
    have key : ∀ j, j < t → Le op (lane op r x n t j) (loop op r x n) := fun j hj => by
      have e : ∀ i, i < n → Le op (x i) (loop op r x n) := fun i hi =>
        hl.1 _ (Or.inr (List.mem_map.2 ⟨i, List.mem_range.2 hi, rfl⟩))
      have hr : Le op r (loop op r x n) := hl.1 _ (Or.inl rfl)
      have b := in_bounds lo hj
      exact op_le h (op_le h hr (e _ b.1)) (op_le h hr (e _ b.2))
    rcases ha with rfl | ha
    · exact key j0 ((all j0).2 (Or.inl rfl))
    · obtain ⟨j, hj, rfl⟩ := List.mem_map.1 ha
      exact key j ((all j).2 (Or.inr hj))
  · -- `r` and every element of the loop are in some lane.
    have key : ∀ j, j < t → Le op (lane op r x n t j) (tier op r x n t j0 js) := fun j hj => by
      rcases (all j).1 hj with rfl | hj
      · exact ht.1 _ (Or.inl rfl)
      · exact ht.1 _ (Or.inr (List.mem_map.2 ⟨j, hj, rfl⟩))
    rcases ha with rfl | ha
    · have h0 : j0 < t := (all j0).2 (Or.inl rfl)
      exact Le.trans h (Le.trans h (le_left h _ _) (le_left h _ _)) (key j0 h0)
    · obtain ⟨i, hi', rfl⟩ := List.mem_map.1 ha
      obtain ⟨j, hj, e | e⟩ := covers lo hi (List.mem_range.1 hi')
      · subst e
        exact Le.trans h (Le.trans h (le_right h r _) (le_left h _ _)) (key i hj)
      · subst e
        exact Le.trans h (Le.trans h (le_right h r _) (le_right h _ _)) (key j hj)

-- §4. "Any lane nonzero" -----------------------------------------------------------------------

theorem any_eq (p : Nat → Bool) {n t : Nat} (lo : t ≤ n) (hi : n ≤ 2 * t) :
    (List.range t).any (fun j => p j || p (n - t + j)) = (List.range n).any p := by
  rw [Bool.eq_iff_iff, List.any_eq_true, List.any_eq_true]
  constructor
  · rintro ⟨j, hj, e⟩
    have b := in_bounds lo (List.mem_range.1 hj)
    rcases Bool.or_eq_true _ _ ▸ e with e | e
    · exact ⟨j, List.mem_range.2 b.1, e⟩
    · exact ⟨_, List.mem_range.2 b.2, e⟩
  · rintro ⟨i, hi', e⟩
    obtain ⟨j, hj, c | c⟩ := covers lo hi (List.mem_range.1 hi')
    · subst c; exact ⟨i, List.mem_range.2 hj, by simp [e]⟩
    · subst c; exact ⟨j, List.mem_range.2 hj, by simp [e]⟩

-- §5. The guards -------------------------------------------------------------------------------

/-- The tier the guards pick for `n` elements, trying `t`, `t / 2`, .. `m` (`k` of them);
    `none` leaves them to the scalar loop. -/
def pick (m n : Nat) : Nat → Option Nat
  | 0 => none
  | k + 1 => if m * 2 ^ k ≤ n then some (m * 2 ^ k) else pick m n k

theorem pick_sound (m n : Nat) : ∀ k t, n < m * 2 ^ k → pick m n k = some t → t ≤ n ∧ n ≤ 2 * t
  | 0, _, _, h => by simp [pick] at h
  | k + 1, t, lt, h => by
      simp only [pick] at h
      split at h
      · next c =>
        cases h
        have : m * 2 ^ (k + 1) = 2 * (m * 2 ^ k) := by rw [Nat.pow_succ]; ac_rfl
        omega
      · next c => exact pick_sound m n k t (by omega) h

/-- What the scalar loop still gets: fewer than the smallest tier. -/
theorem pick_none (m n : Nat) (pos : 0 < m) : ∀ k, n < m * 2 ^ k → pick m n k = none → n < m
  | 0, lt, _ => by simpa using lt
  | k + 1, _, h => by
      simp only [pick] at h
      split at h
      · cases h
      · next c => exact pick_none m n pos k (by omega) h

-- §6. Which operations -------------------------------------------------------------------------

theorem and_aci (w : Nat) : ACI (fun a b : BitVec w => a &&& b) :=
  ⟨BitVec.and_assoc, BitVec.and_comm, fun _ => BitVec.and_self⟩

theorem or_aci (w : Nat) : ACI (fun a b : BitVec w => a ||| b) :=
  ⟨BitVec.or_assoc, BitVec.or_comm, fun _ => BitVec.or_self⟩

/-- Any minimum or maximum by an injective integer key: signed and unsigned, either direction. -/
theorem min_aci {β : Type} (key : β → Int) (inj : ∀ a b, key a = key b → a = b) :
    ACI (fun a b : β => if key a ≤ key b then a else b) := by
  refine ⟨fun a b c => ?_, fun a b => ?_, fun a => by simp⟩
  · by_cases h1 : key a ≤ key b <;> by_cases h2 : key b ≤ key c <;> simp only [h1, h2, ite_true, ite_false]
    · have : key a ≤ key c := by omega
      simp [this]
    · have : ¬ key a ≤ key c := by omega
      simp [this]
  · by_cases h1 : key a ≤ key b <;> by_cases h2 : key b ≤ key a <;> simp only [h1, h2, ite_true, ite_false]
    · exact inj a b (by omega)
    · omega

theorem umin_aci (w : Nat) : ACI (fun a b : BitVec w => if (a.toNat : Int) ≤ b.toNat then a else b) :=
  min_aci (fun a : BitVec w => (a.toNat : Int)) fun _ _ h => BitVec.eq_of_toNat_eq (by omega)

theorem umax_aci (w : Nat) : ACI (fun a b : BitVec w => if -(a.toNat : Int) ≤ -b.toNat then a else b) :=
  min_aci (fun a : BitVec w => -(a.toNat : Int)) fun _ _ h => BitVec.eq_of_toNat_eq (by omega)

theorem smin_aci (w : Nat) : ACI (fun a b : BitVec w => if a.toInt ≤ b.toInt then a else b) :=
  min_aci (fun a : BitVec w => a.toInt) fun _ _ h => BitVec.eq_of_toInt_eq h

theorem smax_aci (w : Nat) : ACI (fun a b : BitVec w => if -a.toInt ≤ -b.toInt then a else b) :=
  min_aci (fun a : BitVec w => -a.toInt) fun _ _ h => BitVec.eq_of_toInt_eq (by omega)

/-- A sum counts the overlap twice, so the pass must reject it. -/
theorem add_not_idem : ¬ ACI (fun a b : BitVec 8 => a + b) := fun h => absurd (h.idem 1#8) (by decide)

/-- So does an exclusive or. -/
theorem xor_not_idem : ¬ ACI (fun a b : BitVec 8 => a ^^^ b) := fun h => absurd (h.idem 1#8) (by decide)

-- §7. Regrouping -------------------------------------------------------------------------------

/-- `((r ∘ t) ∘ t₁) ∘ .. = r ∘ ((t ∘ t₁) ∘ ..)`. -/
theorem regroup (assoc : ∀ a b c, op (op a b) c = op a (op b c)) (r t : α) (ts : List α) :
    (t :: ts).foldl op r = op r (ts.foldl op t) := by
  rw [List.foldl_cons]
  induction ts generalizing t with
  | nil => rfl
  | cons u us ih => rw [List.foldl_cons, List.foldl_cons, assoc]; exact ih (op t u)

/-- A step may have its operands in either order. -/
theorem regroup_step (comm : ∀ a b, op a b = op b a) (r t : α) (swapped : Bool) :
    (if swapped then op t r else op r t) = op r t := by
  cases swapped <;> simp [comm t r]

theorem add_assoc' (w : Nat) (a b c : BitVec w) : a + b + c = a + (b + c) := BitVec.add_assoc a b c
theorem mul_assoc' (w : Nat) (a b c : BitVec w) : a * b * c = a * (b * c) := BitVec.mul_assoc a b c
theorem xor_assoc' (w : Nat) (a b c : BitVec w) : a ^^^ b ^^^ c = a ^^^ (b ^^^ c) := BitVec.xor_assoc a b c

end OverlapReduction

#print axioms OverlapReduction.tier_eq_loop
#print axioms OverlapReduction.any_eq
#print axioms OverlapReduction.pick_sound
#print axioms OverlapReduction.pick_none
#print axioms OverlapReduction.last_address
#print axioms OverlapReduction.smax_aci
#print axioms OverlapReduction.regroup
#print axioms OverlapReduction.mul_assoc'
