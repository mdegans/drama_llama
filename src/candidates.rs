//! Candidate token container and sampling methods.

use std::{
    num::{NonZeroUsize, TryFromIntError},
    ops::Index,
};

use partial_sort::PartialSort;

use crate::{
    backend::Model,
    ngram::NGramStats,
    sample::{choose_candidate, SampleError},
    Probability, RepetitionOptions, SamplerConfig, Token, TokenData,
};

#[cfg(feature = "llama-cpp")]
use llama_cpp_sys_3::llama_token_data_array;
#[cfg(feature = "llama-cpp")]
use std::ops::Deref;

/// Sort state of the candidates.
#[derive(Debug, Clone, Copy, PartialEq, Default)]
pub enum Sorted {
    /// The candidates may or may not be sorted.
    #[default]
    Unknown,
    /// The candidates are sorted because there is only one candidate left. In
    /// this case they are sorted by id, logit, and probability.
    One,
    /// The candidates are sorted until index `k` by id.
    ById { k: NonZeroUsize },
    /// The candidates are sorted until index `k` in order of most likely to
    /// least likely. This also means the candidates are sorted by probability,
    /// although probabilities may not yet be calculated.
    ///
    /// See [`Candidates::softmax`] for calculating probabilities.
    ByLogit { k: NonZeroUsize },
}

impl Sorted {
    /// Get the number of candidates that are sorted to by id. None is
    /// returned if the state is not [`Sorted::ByLogit`] or [`Sorted::One`].
    pub fn by_id(&self) -> Option<NonZeroUsize> {
        match self {
            Self::ById { k } => Some(*k),
            Self::One => Some(NonZeroUsize::new(1).unwrap()),
            _ => None,
        }
    }
    /// Get the number of candidates that are sorted to by logit. None is
    /// returned if the state is not [`Sorted::ByLogit`] or [`Sorted::One`].
    pub fn by_logit(&self) -> Option<NonZeroUsize> {
        match self {
            Self::ByLogit { k } => Some(*k),
            Self::One => Some(NonZeroUsize::new(1).unwrap()),
            _ => None,
        }
    }
}

#[cfg(feature = "llama-cpp")]
pub struct TokenDataArray<'a> {
    arr: llama_token_data_array,
    candidates: &'a mut Candidates,
}

#[cfg(feature = "llama-cpp")]
impl TokenDataArray<'_> {
    /// Get the number of candidates in the array.
    pub fn len(&self) -> NonZeroUsize {
        self.candidates.len().min(self.arr.size.try_into().unwrap())
    }

    /// Get a slice of the candidates in the array.
    ///
    /// # Panics
    /// * If the arr.size has been modified to be out of bounds.
    pub fn as_slice(&self) -> &[TokenData] {
        assert!(self.arr.size == self.len().get());
        unsafe {
            std::slice::from_raw_parts(
                self.arr.data as *const TokenData,
                self.len().get(),
            )
        }
    }

    /// Get a mutable slice of the candidates in the array.
    pub fn as_mut_slice(&mut self) -> &mut [TokenData] {
        self.arr.size = self.len().get();
        self.candidates.sort_state = Sorted::Unknown;
        self.candidates.softmax_applied_to = None;
        unsafe {
            std::slice::from_raw_parts_mut(
                self.arr.data as *mut TokenData,
                self.len().get(),
            )
        }
    }

    /// Get the inner `llama_token_data_array` as a reference.
    ///
    /// # Panics
    /// * If the arr.size has been modified to be out of bounds.
    // Renaming or moving to the `AsRef` trait is a public-API break; a
    // trait impl also can't carry the size-invariant `# Panics` contract.
    // Revisit for 1.0 — see `.claude/memory/one_dot_oh_wishlist.md`.
    #[allow(clippy::should_implement_trait)]
    pub fn as_ref(&self) -> &llama_token_data_array {
        assert!(self.arr.size == self.len().get());
        &self.arr
    }

    /// Get the inner `llama_token_data_array` as a mutable reference.
    ///
    /// # Safety
    /// * The `arr.size` is guaranteed to be valid as long as the Candidates
    ///   struct is not modified.
    /// * The Candidates struct must outlive the pointer in the array since
    ///   it points to the candidate data.
    /// * If `arr.size` is shrunk, the Candidates struct must be truncated to
    ///   the new size. Growing the candidates is not allowed and will cause
    ///   a panic or truncation on the next access.
    // Public-API break to rename; and `AsMut` is the wrong contract anyway
    // — this resets sort/softmax state as a side effect, which `AsMut::as_mut`
    // must not. Revisit for 1.0 — see `.claude/memory/one_dot_oh_wishlist.md`.
    #[allow(clippy::should_implement_trait)]
    pub fn as_mut(&mut self) -> &mut llama_token_data_array {
        self.arr.size = self.len().get();
        self.candidates.sort_state = Sorted::Unknown;
        self.candidates.softmax_applied_to = None;
        &mut self.arr
    }

    /// Convert into the inner `llama_token_data_array`.
    ///
    /// # Safety
    /// * The `arr.size` is guaranteed to be valid as long as the Candidates
    ///   struct is not modified.
    /// * The Candidates struct must outlive the array.
    /// * Prefer methods that hold a reference to the Candidates struct.
    /// * If `arr.size` is shrunk, the Candidates struct must be truncated to
    ///   the new size. Growing the candidates is not allowed and will cause
    ///   a panic or truncation on the next access.
    pub fn into_inner(mut self) -> llama_token_data_array {
        self.arr.size = self.len().get();
        self.candidates.sort_state = Sorted::Unknown;
        self.candidates.softmax_applied_to = None;
        self.arr
    }

    /// Get a pointer to the inner [`llama_token_data_array`]. Provided for
    /// compatability with [`llama_cpp_sys_3`] and friends.
    ///
    /// # Panics
    /// * If the arr.size has been modified to be out of bounds.
    ///
    ///
    /// # Safety
    /// * The `arr.size` is guaranteed to be valid as long as the Candidates
    ///   struct is not modified.
    /// * The Candidates struct and self must outlive the pointer in the array.
    /// * Prefer methods that hold a reference to the Candidates struct.
    pub fn as_ptr(&self) -> *const llama_token_data_array {
        assert!(self.arr.size == self.len().get());
        &self.arr
    }

    /// Get a mutable pointer to the inner [`llama_token_data_array`]. Provided
    /// for compatability with [`llama_cpp_sys_3`] and friends.
    ///
    /// # Safety
    /// * The `arr.size` is guaranteed to be valid as long as the Candidates
    ///   struct is not modified.
    /// * The Candidates struct and self must outlive the pointer in the array.
    /// * Prefer methods that hold a reference to the Candidates struct.
    /// * If `arr.size` is shrunk, the Candidates struct must be truncated to
    ///   the new size. Growing the candidates is not allowed and will cause
    ///   a panic or truncation on the next access.
    pub fn as_mut_ptr(&mut self) -> *mut llama_token_data_array {
        self.arr.size = self.len().get();
        self.candidates.sort_state = Sorted::Unknown;
        self.candidates.softmax_applied_to = None;
        &mut self.arr
    }
}

#[cfg(feature = "llama-cpp")]
impl Deref for TokenDataArray<'_> {
    type Target = llama_token_data_array;

    fn deref(&self) -> &Self::Target {
        &self.arr
    }
}

/// A container for candidate tokens.
///
/// It is guaranteed, when not using unsafe methods, that:
/// * The number of candidates is **at least 1** and at most `i32::MAX`.
///
/// `Clone` duplicates the full candidate vector (~3 MB at 250k vocab) —
/// cheap next to a decode, but hot-path callers should clone only when
/// they actually need a pre-fold snapshot (see `lazy_grammar`).
#[derive(Clone)]
pub struct Candidates {
    /// Cached state of whether the candidates are sorted, by what, and to what
    /// index. This is used to avoid unnecessary sorting.
    pub(crate) sort_state: Sorted,
    /// A cached state whether, and to what index, the softmax has been applied.
    /// This does not guarantee that the candidates are sorted by logit.
    pub(crate) softmax_applied_to: Option<NonZeroUsize>,
    /// The actual candidate tokens.
    pub(crate) data: Vec<TokenData>,
}

static_assertions::assert_impl_all!(Candidates: Send, Sync);

#[derive(Debug, thiserror::Error, derive_more::From)]
#[non_exhaustive]
pub enum CandidatesNewError {
    #[error("Could not convert vocabulary size to i32 because: `{0}`.")]
    OutOfRange(TryFromIntError),
    #[error("Number of candidates must be > 0. Got `{0}`.")]
    NotEnoughCandidates(i32),
}

static_assertions::assert_impl_all!(CandidatesNewError: Send, Sync);

impl Candidates {
    /// Create a new Candidates container with a given vocabulary size. The IDs
    /// of the candidates will be in the range [0, n_vocab].
    pub fn new<N>(n_vocab: N) -> Result<Self, CandidatesNewError>
    where
        N: TryInto<i32, Error = TryFromIntError> + Copy,
    {
        // check upper bound
        let n_vocab: i32 = n_vocab.try_into()?;
        // check lower bound
        if n_vocab < 1 {
            return Err(CandidatesNewError::NotEnoughCandidates(n_vocab));
        }

        Ok(Self::from_i32(n_vocab))
    }

    // This is private because we don't want to expose the ability to create a
    // Candidates container with a negative number of candidates because it is
    // used as an array index in the c++ api (and ours) which could lead to
    // memory unsafety.
    fn from_i32(n_vocab: i32) -> Self {
        let data: Vec<TokenData> = (0_i32..n_vocab)
            .map(|id| TokenData {
                id,
                logit: 0.0,
                p: 0.0,
            })
            .collect();

        let sort_state = if data.len() == 1 {
            // Special case.
            Sorted::One
        } else {
            // We are sorted by id because we just initialized the data in
            // sorted order.
            Sorted::ById {
                k: data.len().try_into().unwrap(),
            }
        };

        Self {
            data,
            sort_state,
            softmax_applied_to: None,
        }
    }

    /// Create a new Candidates container from a Vec of [`TokenData`].
    ///
    /// Time complexity is O(n) where n is the number of candidates because the
    /// candidates are checked for sorting. See
    /// [`Candidates::from_vec_unchecked`] for a version that does not check if
    /// the candidates are sorted. Partial sort is not checked (yet).
    ///
    /// # Panics
    /// * If `data` is empty.
    /// * If the IDs in `data` are not contiguous from 0 to n-1.
    // TODO: Make fallible and return a Result.
    pub fn from_vec(data: Vec<TokenData>) -> Self {
        assert!(!data.is_empty());

        let sort_state = if data.len() == 1 {
            // Special case.
            Sorted::One
        } else {
            let mut by_logit = true;
            let mut by_id = true;

            for pair in data.windows(2) {
                if by_id && pair[0].id > pair[1].id {
                    by_id = false;
                }
                if by_logit && pair[0].logit < pair[1].logit {
                    by_logit = false;
                }
            }

            if by_id {
                Sorted::ById {
                    k: data.len().try_into().unwrap(),
                }
            } else if by_logit {
                Sorted::ByLogit {
                    k: data.len().try_into().unwrap(),
                }
            } else {
                Sorted::Unknown
            }
        };

        Self {
            data,
            sort_state,
            softmax_applied_to: None,
        }
    }

    /// Convert from an iterable of logit values. The IDs are assigned in order
    /// of the logit values starting from 0.
    ///
    /// # Panics
    /// * If the iterator is empty.
    pub fn from_logits<T>(it: T) -> Self
    where
        T: IntoIterator<Item = f32>,
    {
        Self::from_iter((0..).zip(it).map(|(id, logit)| TokenData {
            id,
            logit,
            p: 0.0,
        }))
    }

    /// Create a new Candidates container from a [`Vec`] without checking if the
    /// candidates are sorted.
    ///
    /// The sort state is set to [`Sorted::Unknown`] and the softmax applied to
    /// is set to None.
    // This is const because Vec has const constructors and there is no reason
    // not to make it const. As of writing, the const constructors only allow
    // empty Vecs, but this may change in the future since C++ has constexpr
    // constructors for std::vector since C++20. By the time Rust has it,
    // Vec::len will probably also be const and this will be able to be checked
    // at compile time. Creating a const container of candidates may be useful
    // for intializing const candidate masks or other uses.
    pub const fn from_vec_unchecked(data: Vec<TokenData>) -> Self {
        Self {
            data,
            sort_state: Sorted::Unknown,
            softmax_applied_to: None,
        }
    }

    /// Create a new Candidates container from a [`Vec`] without checking if the
    /// candidates are sorted. This is safe, but if the candidates are not
    /// really sorted or softmaxed, it will break things. It will not, however,
    /// cause memory unsafety.
    pub const fn from_vec_unchecked_full(
        data: Vec<TokenData>,
        sort_state: Sorted,
        softmax_applied_to: Option<NonZeroUsize>,
    ) -> Self {
        Self {
            data,
            sort_state,
            softmax_applied_to,
        }
    }

    /// Returns the number of candidates. This is guaranteed to be at least 1
    /// and at most the vocabulary size the candidates were created with.
    pub fn len(&self) -> NonZeroUsize {
        self.data.len().try_into().unwrap()
    }

    /// Returns `Some(TokenData)` if there is only one candidate.
    pub fn is_one(&self) -> Option<TokenData> {
        if self.len().get() == 1 {
            Some(self.data[0])
        } else {
            None
        }
    }

    /// Get the [`Sorted`] state of the candidates. This can be use to check
    /// whether the candidates are sorted, by what, and to what index.
    ///
    /// ```rust
    /// # use std::num::NonZeroUsize;
    /// use drama_llama::{Candidates, Sorted};
    ///
    /// let k = NonZeroUsize::new(10).unwrap();
    /// let candidates = Candidates::new(k.get()).unwrap();
    /// assert!(candidates.is_sorted().by_id().is_some_and(|n| n == k));
    /// assert_eq!(candidates.is_sorted(), Sorted::ById { k });
    /// ```
    pub const fn is_sorted(&self) -> Sorted {
        self.sort_state
    }

    /// Truncate the candidates to a new length. If the new length is greater
    /// than the current length, this does nothing.
    ///
    /// Note that this does not change the allocated capacity of the candidates.
    pub fn truncate(mut self, new_len: NonZeroUsize) -> Self {
        self.data.truncate(self.len().min(new_len).get());
        self
    }

    /// Select a candidate by index, throwing out the rest, leaving only the
    /// selected candidate in self.
    pub fn select(mut self, index: usize) -> Self {
        self.data = vec![self[index]];
        self.sort_state = Sorted::One;
        self.softmax_applied_to = None;
        self
    }

    /// Sort the candidates by the desired [`Sorted`] state. If the state is
    /// already fulfilled this method does nothing. If [`Sorted::Unknown`] is
    /// requested, the sort state is reset to [`Sorted::Unknown`]. Generally,
    /// this doens't make sense to request, but it is allowed.
    ///
    /// **Truncates to `k.`**
    ///
    /// Time complexity is O(n log k) where n is the number of candidates and k
    /// is the number of candidates to sort to (partial sort). If the candidates
    /// are already sorted to at least k elements, the time complexity is O(1).
    ///
    /// # Panics
    /// * If SortState::One is requested and there is more than one candidate
    ///   because it would be impossible to know what to sort by in order to
    ///   satisfy the request.
    // It's this way because without it the method would have to return a Result
    // (since none of the other states change the number of candidates) and this
    // way it's more ergonomic.
    pub fn sort(mut self, desired: Sorted) -> Self {
        if self.len().get() == 1 {
            self.sort_state = Sorted::One;
            return self;
        }

        self.sort_state = match desired {
            Sorted::ById { k } => {
                let k = k.min(self.len());

                if let Some(cached_k) = self.sort_state.by_id() {
                    if cached_k >= k {
                        // Enough candidates are already sorted by id.
                        self.sort_state = desired;
                        return self.truncate(k);
                    }
                }

                self.data.partial_sort(k.get(), |a, b| {
                    a.id.partial_cmp(&b.id).unwrap()
                });

                Sorted::ById { k }
            }
            Sorted::ByLogit { k } => {
                let k = k.min(self.len());

                if let Some(cached_k) = self.sort_state.by_logit() {
                    if cached_k.get() >= k.get() {
                        self.sort_state = desired;
                        return self.truncate(k);
                    }
                }

                self.data.partial_sort(k.get(), |a, b| {
                    b.logit.partial_cmp(&a.logit).unwrap()
                });

                Sorted::ByLogit { k }
            }
            // This doesn't make sense to request, but it's allowed becuase in
            // some cases (for example unchecked construction) it may be useful.
            Sorted::Unknown => Sorted::Unknown,
            Sorted::One => {
                if self.len().get() != 1 {
                    panic!("Invalid sort state requested: {desired:?} because there is more than one candidate.");
                }
                Sorted::One
            }
        };

        let k = match self.sort_state {
            Sorted::ById { k } => k,
            Sorted::ByLogit { k } => k,
            _ => unreachable!(),
        };

        if self.len().get() == 1 {
            self.sort_state = Sorted::One;
        }

        self.truncate(k)
    }

    /// Returns a slice of the candidates as [`TokenData`].
    pub fn as_slice(&self) -> &[TokenData] {
        &self.data[0..self.len().get()]
    }

    /// Returns a mutable slice of the candidates as [`TokenData`].
    ///
    /// Invalidates cached:
    /// * Sort state
    /// * Softmax state
    pub fn as_mut_slice(&mut self) -> &mut [TokenData] {
        let len = self.len().get();
        self.sort_state = Sorted::Unknown;
        self.softmax_applied_to = None;
        &mut self.data[0..len]
    }

    /// Get a [`TokenDataArray`] referencing the internal data. It provides
    /// methods for working with the candidates using the C API.
    ///
    /// If a method is called that modifies the candidates, the internal sort
    /// state and softmax state will be invalidated automatically.
    #[cfg(feature = "llama-cpp")]
    pub fn as_token_data_array<'a>(&'a mut self) -> TokenDataArray<'a> {
        TokenDataArray {
            arr: llama_token_data_array {
                data: self.data.as_mut_ptr()
                    as *mut llama_cpp_sys_3::llama_token_data,
                sorted: self
                    .is_sorted()
                    .by_logit()
                    .is_some_and(|n| n == self.len()),
                size: self.len().get(),
                selected: -1,
            },
            candidates: self,
        }
    }

    /// Sample the most likely candidate from the candidates. This is guaranteed
    /// to return a single candidate. [`Candidates::is_one`] can be used to get
    /// and unwrap the candidate without risk of panic.
    ///
    /// If the candidates are already sorted by logit this method's time
    /// complexity is O(1). Otherwise, it is O(n).
    pub fn sample_token_greedy(self) -> Candidates {
        if self.is_sorted().by_logit().is_some() || self.len().get() == 1 {
            // We are sorted by at least one candidate.
            self.truncate(NonZeroUsize::new(1).unwrap())
        } else {
            // Unsorted implementation, find the max logit. Since this is a
            // partial sort, the complexity is O(n).
            self.sort(Sorted::ByLogit {
                k: NonZeroUsize::new(1).unwrap(),
            })
        }
    }

    /// Sorts candidate tokens by their logits to k in descending order and
    /// calculate probabilities for top `k` candidates. **Truncates to `k`.**
    ///
    /// If `k` is greater than the number of candidates or `k` is `None`, all
    /// candidates are softmaxed.
    ///
    /// Time complexity is O(n log k) in cases where the candidates are not
    /// already sorted up to at least k elements by logit. Otherwise, it is
    /// O(k). In cases where the candidates are already softmaxed to k elements,
    /// the time complexity is O(1).
    ///
    /// # Note
    /// * This is a translation of `llama_sample_softmax`.
    /// * Summation of exp(logit) is calculated in f64 for precision. This
    ///   likely doesn't matter, but with many small values, it could.
    pub fn softmax(self, k: Option<NonZeroUsize>) -> Self {
        let k = k.map(|k| k.min(self.len())).unwrap_or(self.len());

        if let Some(cached_k) = self.softmax_applied_to {
            if k == cached_k {
                // We may be softmaxed to k, but unsorted. Since we state that
                // this function sorts to k, we need to sort to k. This is a
                // no-op if we are already sorted to at least k.
                return self.sort(Sorted::ByLogit { k });
            }
        }

        let mut new = self.sort(Sorted::ByLogit { k }).truncate(k);

        // Unwrap can never panic because a class invariant is that there is
        // at least one candidiate.
        let max_logit = new.data.first().unwrap().logit;
        let cum_sum: f64 = new.data.iter_mut().fold(0.0, |sum, token| {
            token.p = (token.logit - max_logit).exp();
            sum + token.p as f64
        });
        let cum_sum: f32 = cum_sum as f32;
        for token in &mut new.data {
            token.p /= cum_sum;
        }

        // We're not changing the logits so we don't need to sort again.

        new.softmax_applied_to = Some(k);

        new
    }

    /// Top-k sampling. Returns the top `k` most likely tokens. If `k` is
    /// greater than the number of candidates, all candidates are returned.
    ///
    /// Time complexity is O(n log k) if the candidates are not already sorted
    /// by logit to at least `k` elements. Otherwise, it is O(1).
    ///
    /// # Note
    /// * This method will sort the candidates by logit to at least `k` elements
    ///   if they are not already sorted to at least `k`. This is equivalent to
    ///   calling `sort(Sorted::ByLogit { k })`.
    pub fn top_k(self, k: NonZeroUsize) -> Self {
        self.sort(Sorted::ByLogit { k })
    }

    /// Top-p sampling (nucleus). Returns the top tokens whose cumulative
    /// probability is less than or equal to `p`.
    ///
    /// It is guaranteed at least one token is selected.
    ///
    /// <https://arxiv.org/abs/1904.09751>
    ///
    /// Time complexity is O(n) where softmax has already been applied.
    /// Otherwise, it is O(n log n).
    ///
    /// # Note
    /// * This method will sort the candidates by logit if they are not already.
    /// * This method will apply the softmax if it has not been applied yet.
    pub fn top_p(self, p: Probability<f64>, min_keep: NonZeroUsize) -> Self {
        if self.data.len() == 1 {
            return self;
        }

        let min_keep = min_keep.min(self.len());
        let mut sum: f64 = 0.0;
        let max_p: f64 = p.into_f();

        let new = self.softmax(None);

        for (i, data) in new.iter().enumerate() {
            sum += data.p as f64;
            if sum >= max_p && i >= min_keep.get() {
                return new.truncate(i.try_into().unwrap());
            }
        }

        new
    }

    /// Min-p sampling.
    ///
    /// As described in: <https://github.com/ggerganov/llama.cpp/pull/3841>
    ///
    /// It is guaranteed at least one token is selected.
    ///
    /// If the candidates are already sorted, this method's complexity is O(n).
    /// Otherwise, it is O(n log n).
    ///
    /// # Note
    /// * This is a translation of `llama_sample_min_p`.
    /// * This *may* sort the candidates by logit if they are not already
    ///   sorted.
    pub fn min_p(
        self,
        p: Probability<f32>,
        mut min_keep: NonZeroUsize,
    ) -> Self {
        if self.data.is_empty() {
            unreachable!("Class invariant violated: There must be at least one candidate.")
        }
        if self.data.len() == 1 {
            return self;
        }

        min_keep = min_keep.min(self.len());

        let p: f32 = p.into_f();

        // TODO: This has just been refactored so it should be checked against
        // the original implementation.

        // If the candidates are not sorted, use the unsorted implementation
        if !self.is_sorted().by_logit().is_some_and(|k| k == self.len()) {
            let mut max_logit: f32 = f32::MAX;
            for candidate in self.data.iter() {
                max_logit = max_logit.max(candidate.logit);
            }

            let min_logit = max_logit + p.ln();
            let filtered_tokens: Vec<TokenData> = self
                .data
                .iter()
                .cloned()
                .filter(|token| token.logit >= min_logit)
                .collect();

            if filtered_tokens.len() >= min_keep.get() {
                return Self::from_vec_unchecked(filtered_tokens);
            }
        }

        let k = self.len();
        let new = self.sort(Sorted::ByLogit { k });

        // min logit for p_i >= p * p_max
        let min_logit = new.data.first().unwrap().logit + p.ln();

        // skip 1 because the first token is always selected
        for (i, token) in new.iter().enumerate().skip(1) {
            if token.logit < min_logit && i >= min_keep.get() {
                // This can never panic because we just skipped the first token.
                return new.truncate(i.try_into().unwrap());
            }
        }

        // All tokens passed the min_logit filter (e.g. all logits are equal).
        new
    }

    /// Tail free sampling.
    ///
    /// <https://www.trentonbricken.com/Tail-Free-Sampling/>
    ///
    /// Time complexity is O(n) where softmax has already been applied to n.
    /// Otherwise, it is O(n log n).
    ///
    /// # Note
    /// * This is a translation of `llama_sample_tail_free`.
    /// * This method may apply the softmax if it has not been applied yet.
    pub fn tail_free(
        self,
        z: Probability<f32>,
        mut min_keep: NonZeroUsize,
    ) -> Self {
        if self.data.len() <= 2 {
            return self;
        }

        min_keep = min_keep.min(self.len());

        let z = z.into_f();

        let new = self.softmax(None);

        // Compute the first and second derivatives
        let first_derivatives: Vec<f32> = new
            .data
            .windows(2)
            .map(|pair| pair[0].p - pair[1].p)
            .collect();
        // Absolute value of the second derivatives
        let mut second_derivatives: Vec<f32> = first_derivatives
            .windows(2)
            .map(|pair| (pair[0] - pair[1]).abs())
            .collect();

        let sum: f64 = second_derivatives
            .iter()
            .fold(0.0, |sum, x| sum + f64::from(*x));

        if sum > 1e-6 {
            for value in second_derivatives.iter_mut() {
                *value /= sum as f32;
            }
        } else {
            let len: f32 = second_derivatives.len() as f32;
            for value in second_derivatives.iter_mut() {
                *value = 1.0 / len;
            }
        }

        let mut sum: f64 = 0.0;
        for (i, value) in second_derivatives.iter().enumerate() {
            sum += f64::from(*value);
            if sum > f64::from(z) && i >= min_keep.get() {
                return new.truncate(i.try_into().unwrap());
            }
        }

        new
    }

    /// Locally typical sampling.
    ///
    /// <https://arxiv.org/abs/2202.00666>
    ///
    /// Time complexity is O(n) where softmax has already been applied to n.
    /// Otherwise, it is O(n log n).
    ///
    /// # Note
    /// * This is a translation of `llama_sample_typical`.
    /// * This method will apply the softmax if it has not been applied yet.
    pub fn locally_typical(
        self,
        p: Probability<f32>,
        min_keep: NonZeroUsize,
    ) -> Self {
        if self.data.is_empty() {
            unreachable!("Class invariant violated: There must be at least one candidate.")
        }
        if self.data.len() == 1 {
            return self;
        }

        let min_keep: usize = min_keep.min(self.len()).get();

        let new = self.softmax(None);

        let entropy: f64 = new.iter().fold(0.0, |sum, token| {
            sum - f64::from(token.p) * f64::from(token.p).ln()
        });

        // Compute the absolute difference between negative log probability and
        // entropy for each candidate
        let shifted_scores: Vec<f64> = new
            .iter()
            .map(|token| {
                if token.p != 0.0 {
                    (f64::from(token.p).ln() - entropy)
                        .abs()
                        .clamp(f64::MIN, f64::MAX)
                } else {
                    // If p is 0, the entropy is 0 and the score is infinity.
                    f64::MAX
                }
            })
            .collect();

        // Sort tokens based on the shifted scores and their corresponding
        // indices.
        let mut indices: Vec<usize> = (0..new.data.len()).collect();
        indices.sort_by(|&a, &b| {
            shifted_scores[a].partial_cmp(&shifted_scores[b]).unwrap()
        });

        // Compute the cumulative sum of the probabilities of the sorted tokens
        let mut sum: f64 = 0.0;
        let mut new_len: usize = indices.len();
        for (i, index) in indices.iter().enumerate() {
            sum += f64::from(new.data[*index].p);
            if sum >= f64::from(p.into_f()) && i >= min_keep - 1 {
                new_len = i + 1;
                break;
            }
        }

        indices
            .iter()
            .take(new_len)
            .map(|&index| new.data[index])
            .collect()
    }

    /// Mirostat sampling. Guaranteed to return a single candidate.
    ///
    /// Time complexity is O(**max_keep**) where softmax has already been
    /// applied to n. Otherwise, it is O(n log n).
    ///
    /// # Note
    /// * This is a translation of `llama_sample_token_mirostat`.
    /// * The public API will likely change since this sampling method is
    ///   very different from the others and doesn't return a Candidate
    ///   container.
    pub fn mirostat(
        self,
        rng: &mut rand_pcg::Pcg64Mcg,
        tau: f32,
        eta: f32,
        max_keep: Option<NonZeroUsize>,
        opt_mu: &mut Option<f32>,
    ) -> Candidates {
        if self.data.is_empty() {
            unreachable!("Class invariant violated: There must be at least one candidate.")
        }
        if self.data.len() == 1 {
            return self;
        }

        let new = self.softmax(None);
        let m = max_keep
            .unwrap_or(NonZeroUsize::new(100).unwrap())
            .min(new.len())
            .get();
        // mu is initialized to 2 * tau if not provided
        let mu = opt_mu.unwrap_or(2.0 * tau);

        // Estimate s_hat using the most probable m tokens
        let mut t_i;
        let mut b_i;
        let mut sum_ti_bi = 0.0;
        let mut sum_ti_sq = 0.0;
        for i in 0..m - 1 {
            t_i = ((i + 2) as f32 / (i + 1) as f32).ln();
            b_i = (new[i].p / new[i + 1].p).ln();
            sum_ti_bi += t_i * b_i;
            sum_ti_sq += t_i * t_i;
        }
        let s_hat = sum_ti_bi / sum_ti_sq;

        // Compute k from the estimated s_hat and target suprise value
        let epsilon_hat = s_hat - 1.0;
        let k: f32 = ((epsilon_hat * (mu * mu))
            / (1.0 - (-epsilon_hat).powf(new.len().get() as f32)))
        .powf(1.0 / s_hat);
        let k: NonZeroUsize = (k as usize).try_into().unwrap();

        // Sample the next word X using top-k sampling
        // TODO: in the future we may return the candidates here to give more
        // control over how a token is chosen and to make the Candidate API more
        // consistent.
        let new = choose_candidate(rng, new.top_k(k));

        // Compute error as the difference between observed suprise and target
        // surprise value
        let observed_surprise = -(new.is_one().unwrap().p.log2());
        let e = observed_surprise - tau;

        // Update mu using the learning rate and error
        *opt_mu = Some(mu - eta * e);

        new
    }

    /// Mirostat V.2 sampling. Guaranteed to return a single Candidate.
    ///
    /// Time complexity is O(**max_keep**) where softmax has already been
    /// applied to n. Otherwise, it is O(n log n).
    ///
    /// # Note
    /// * This is a translation of `llama_sample_token_mirostat_v2` but differs
    ///   slightly in that `max_keep` is supported. If the original behavior is
    ///   desired, set `max_keep` to `self.len()`. The defualt is 100 like v1 with
    ///   the rationale that more than 100 candidates is likely to be too many.
    pub fn mirostat_v2(
        self,
        rng: &mut rand_pcg::Pcg64Mcg,
        tau: f32,
        eta: f32,
        max_keep: Option<NonZeroUsize>,
        opt_mu: &mut Option<f32>,
    ) -> Candidates {
        if self.data.is_empty() {
            unreachable!("Class invariant violated: There must be at least one candidate.")
        }
        if self.data.len() == 1 {
            return self;
        }
        let new = self.softmax(None);
        // mu is initialized to 2 * tau if not provided
        let mu = opt_mu.unwrap_or(2.0 * tau);
        let m = max_keep
            .unwrap_or(NonZeroUsize::new(100).unwrap())
            .min(new.len())
            .get();

        // Truncate the words with surprise values greater than mu
        let mut end: usize = m;
        for (i, candidate) in new.data[..m].iter().enumerate().skip(1) {
            if -candidate.p.log2() > mu {
                end = i;
                break;
            }
        }

        let new = choose_candidate(rng, new.truncate(end.try_into().unwrap()));

        // Compute error as the difference between observed surprise and target
        // surprise value
        let observed_surprise = -(new.is_one().unwrap().p.log2());
        let e = observed_surprise - tau;

        // Update mu using the learning rate and error
        *opt_mu = Some(mu - eta * e);

        new
    }

    /// Temperature scaling. Divides every logit by `t`, flattening
    /// (`t > 1.0`) or sharpening (`t < 1.0`) the distribution.
    /// `t <= 0.0` collapses to greedy (argmax), matching `llama.cpp`.
    ///
    /// Time complexity is O(n). Sort order is unchanged (positive
    /// divisor), but probabilities are stale afterwards, so any applied
    /// softmax is invalidated.
    pub fn temperature(mut self, t: f32) -> Self {
        if t <= 0.0 {
            return self.sample_token_greedy();
        }
        if t == 1.0 {
            return self;
        }

        for token in self.data.iter_mut() {
            token.logit /= t;
        }

        // Scaling changes the distribution but not the ordering.
        self.softmax_applied_to = None;
        self
    }

    /// Entropy sampling.
    ///
    /// Time complexity is O(n) where softmax has already been applied to n.
    /// Otherwise, it is O(n log n).
    pub fn apply_entropy(
        self,
        min_temp: f64,
        max_temp: f64,
        exp_val: f64,
    ) -> Self {
        if min_temp < 0.0
            || max_temp < 0.0
            || min_temp > max_temp
            || self.data.len() <= 1
        {
            return self;
        }

        // Calculate maximum possible entropy
        let max_entropy: f64 = -(1.0 / self.len().get() as f64).ln();

        let mut new = self.softmax(None);

        // Calculate entropy of the softmax probabilities
        let mut entropy: f64 = 0.0;
        for token in new.iter() {
            // ensure no log(0)
            if token.p > 0.0 {
                entropy -= f64::from(token.p) * f64::from(token.p).ln();
            }
        }

        // Normalize entropy
        let normalized_entropy: f64 = entropy / max_entropy;

        // Map the normalized entropy to the temperature range using the power
        // function
        let dyn_temp: f64 =
            min_temp + (max_temp - min_temp) * normalized_entropy.powf(exp_val);

        // Apply the temperature to the logits
        for token in new.data.iter_mut() {
            token.logit /= dyn_temp as f32;
        }

        // What we did above doesn't change the order of the candidates, so we
        // don't need to sort again.
        debug_assert!(new
            .data
            .windows(2)
            .all(|pair| pair[0].logit >= pair[1].logit));

        new
    }

    /// Split P sampling. Softmax to `max_keep` and return the top tokens split
    /// at the point where the difference between probabilities is greatest.
    ///
    /// Time complexity is O(max_keep) where softmax has already been applied to
    /// max_keep. Otherwise, it is O(max_keep log max_keep). `max_keep` defaults
    /// to the number of candidates.
    ///
    /// It is guaranteed that at least one token is selected.
    ///
    /// # Panics
    /// * if `min_keep` is greater than `max_keep`.
    ///
    /// # Note
    /// * This applies the softmax to `max_keep` if it has not been applied yet.
    // Note: I wrote this after observing the point where candidates are split
    // most of the time. This is my own method and not a part of `llama.cpp`.
    // Likewise `split_l` is also my own method. The name is inspired by split
    // pea soup and subject to change.
    //
    // I don't know how this will perform in practice. It's just an idea based
    // on observation and intuition. This is similar to nucleus sampling but
    // instead of using probability mass, it uses a difference in probability
    // (or logit) to split the candidates. - mdegans
    pub fn split_p(
        self,
        min_keep: NonZeroUsize,
        max_keep: Option<NonZeroUsize>,
    ) -> Self {
        if self.data.is_empty() {
            unreachable!("Class invariant violated: There must be at least one candidate.")
        }
        if self.data.len() == 1 {
            return self;
        }
        let new = self.softmax(max_keep);

        let min_keep = min_keep.min(new.len()).get();
        let max_keep = max_keep
            .map(|k| k.min(new.len()))
            .unwrap_or(new.len())
            .get();

        assert!(
            min_keep <= max_keep,
            "min_keep must be less than or equal to max_keep"
        );

        let mut max_diff = 0.0;
        let mut split_idx = 0;
        for (i, pair) in new.data[..max_keep].windows(2).enumerate() {
            let diff = (pair[0].p - pair[1].p).abs();
            if diff > max_diff {
                max_diff = diff;
                split_idx = i + 1;
            }
        }

        new.truncate(split_idx.max(min_keep).try_into().unwrap())
    }

    /// Split L sampling. Sort the candidates by logit to `max_keep` and return
    /// the top tokens split at the point where the difference between logits is
    /// greatest.
    ///
    /// Time complexity is O(max_keep). `max_keep` defaults to the number of
    /// candidates.
    ///
    /// It is guaranteed that at least one token is selected.
    ///
    /// # Panics
    /// * if `min_keep` is greater than `max_keep`.
    // I wrote this after `split_p` and it's based on the same idea, but since
    // the relationship between logit and probability is not linear, it's not
    // guaranteed to return the same results, or even good results... but it is
    // probably faster than most other methods. - mdegans
    pub fn split_l(
        self,
        min_keep: NonZeroUsize,
        max_keep: Option<NonZeroUsize>,
    ) -> Self {
        if self.data.is_empty() {
            unreachable!("Class invariant violated: There must be at least one candidate.")
        }
        if self.data.len() == 1 {
            return self;
        }
        let max_keep =
            max_keep.map(|k| k.min(self.len())).unwrap_or(self.len());
        let new = self.sort(Sorted::ByLogit { k: max_keep });

        let min_keep = min_keep.get();
        let max_keep = max_keep.get();

        assert!(
            min_keep <= max_keep,
            "min_keep must be less than or equal to max_keep"
        );

        let mut max_diff = 0.0;
        let mut split_idx = 0;
        for (i, pair) in new.data[..max_keep].windows(2).enumerate() {
            let diff = (pair[0].logit - pair[1].logit).abs();
            if diff > max_diff {
                max_diff = diff;
                split_idx = i + 1;
            }
        }

        new.truncate(split_idx.max(min_keep).try_into().unwrap())
    }

    /// Sample a token from the candidates using [`SamplerConfig`] (the
    /// immutable config) and a [`crate::SamplerState`] (the per-call
    /// run-state; construct via [`SamplerConfig::init_state`]).
    ///
    /// Constraint matchers are NOT advanced here. If the chosen token
    /// continues generation, follow up with
    /// [`crate::SamplerState::advance`]; if it terminates generation
    /// (stop sequence, EOG), do not — a terminal token must never
    /// mutate the sampler state (tip invariant).
    pub fn sample_token<M: Model + Sync>(
        self,
        tokens: &[Token],
        opts: &SamplerConfig,
        state: &mut crate::SamplerState,
        model: &M,
    ) -> Result<Token, SampleError> {
        crate::sample::sample_token(tokens, self, opts, state, model)
    }

    /// Apply repetition penalties to the candidates. This code is inspired by
    /// llama.cpp's `llama_sample_repetition_penalties` but supports n-grams
    /// and an [`NGramStats`] object to keep track of n-gram frequencies as
    /// well as other stats like the number of tokens processed.
    ///
    /// `ignored` is the resolved ignore set — see
    /// [`RepetitionOptions::resolved_ignored`].
    ///
    /// # Note
    /// * This method may apply the softmax if it has not been applied yet.
    /// * This method may sort the candidates if they are not already sorted.
    /// * This method may change the logits of the candidates.
    ///
    /// `current_step` is the absolute step for windowed eviction/decay
    /// (see `SamplerState::step`); pass `tokens.len() as u64` for the
    /// simple token-position basis.
    pub fn penalize_repetition(
        self,
        tokens: &[Token],
        current_step: u64,
        opts: &RepetitionOptions,
        ignored: &std::collections::BTreeSet<crate::NGram>,
        freq_map: &mut NGramStats,
    ) -> Result<Candidates, crate::sample::RepetitionError> {
        crate::sample::apply_sample_repetition_ngram(
            self,
            tokens,
            current_step,
            opts,
            ignored,
            freq_map,
        )
    }

    /// Iterates over the candidates.
    pub fn iter(&self) -> std::slice::Iter<'_, TokenData> {
        self.data.iter()
    }

    /// Iterates over the candidates mutably. This invalidates the sort state
    /// and softmax state.
    pub fn iter_mut(&mut self) -> std::slice::IterMut<'_, TokenData> {
        self.sort_state = Sorted::Unknown;
        self.softmax_applied_to = None;
        self.data.iter_mut()
    }

    /// Convert from an iterator without checking class invariants.
    pub fn from_iter_unchecked<T>(it: T) -> Self
    where
        T: IntoIterator<Item = TokenData>,
    {
        let data: Vec<TokenData> = it.into_iter().collect();
        Self::from_vec_unchecked(data)
    }

    /// Capture a top-K snapshot of the pre-everything candidate
    /// distribution without consuming or mutating `self`.
    ///
    /// Computes a fresh full-vocab softmax into an owned buffer (so
    /// `self.data`'s `p` field is read-only here), partial-sorts to
    /// the top `opts.top_k`, applies `opts.p_threshold` while always
    /// retaining the argmax, and optionally computes Shannon entropy
    /// in nats.
    ///
    /// Used by [`crate::TokenPredictor`] when an installed
    /// [`crate::ProbeHook`] declares snapshot appetite via
    /// [`crate::ProbeHook::snapshot_opts`]. Capture cost is paid only
    /// when probing; consumers who don't need the rich data return
    /// `None` from `snapshot_opts` and skip this entirely.
    pub fn capture_snapshot(&self, opts: &SnapshotOpts) -> Snapshot {
        // Re-derive softmax from logits rather than reading `td.p` —
        // candidates immediately out of `from_logits` have `p == 0.0`,
        // and we want capture to be state-pure on `self` regardless
        // of upstream sort/softmax cache.
        let max_logit = self
            .data
            .iter()
            .map(|td| td.logit)
            .fold(f32::NEG_INFINITY, f32::max);

        let mut buf: Vec<TokenData> = self
            .data
            .iter()
            .map(|td| TokenData {
                id: td.id,
                logit: td.logit,
                p: (td.logit - max_logit).exp(),
            })
            .collect();
        // f64 accumulator matches the precision discipline in
        // `Candidates::softmax` — vocab can be ~250K and individual
        // contributions tiny.
        let cum_sum: f64 = buf.iter().map(|td| td.p as f64).sum();
        let inv = (1.0 / cum_sum) as f32;
        for td in buf.iter_mut() {
            td.p *= inv;
        }

        let entropy = if opts.compute_entropy {
            let h: f64 = buf
                .iter()
                .map(|td| {
                    let p = td.p as f64;
                    if p > 0.0 {
                        -p * p.ln()
                    } else {
                        0.0
                    }
                })
                .sum();
            Some(h as f32)
        } else {
            None
        };

        // Top-K extraction. select_nth_unstable_by partitions in O(V),
        // then we sort the head in O(K log K).
        let k = opts.top_k.get().min(buf.len());
        if k < buf.len() {
            buf.select_nth_unstable_by(k - 1, |a, b| {
                b.p.partial_cmp(&a.p).unwrap_or(std::cmp::Ordering::Equal)
            });
            buf.truncate(k);
        }
        buf.sort_unstable_by(|a, b| {
            b.p.partial_cmp(&a.p).unwrap_or(std::cmp::Ordering::Equal)
        });

        // Threshold filter — but always keep the argmax (index 0)
        // regardless of its `p`, so consumers can rely on the sampled
        // token's rank existing for at least the model's top choice.
        if opts.p_threshold > 0.0 && buf.len() > 1 {
            let kept_after_argmax = buf[1..]
                .iter()
                .take_while(|td| td.p >= opts.p_threshold)
                .count();
            buf.truncate(1 + kept_after_argmax);
        }

        let top_k_cumulative_mass: f32 = buf.iter().map(|td| td.p).sum();

        Snapshot {
            top_k: buf,
            entropy,
            top_k_cumulative_mass,
            pieces: None,
        }
    }
}

impl Index<usize> for Candidates {
    type Output = TokenData;

    fn index(&self, index: usize) -> &Self::Output {
        &self.data[index]
    }
}

impl FromIterator<TokenData> for Candidates {
    fn from_iter<T: IntoIterator<Item = TokenData>>(iter: T) -> Self {
        Self::from_vec(iter.into_iter().collect())
    }
}

/// Options controlling [`Candidates::capture_snapshot`].
///
/// Capture cost scales with `top_k` and `compute_entropy`. The defaults
/// (`top_k = 20`, `p_threshold = 0.005`, `compute_entropy = true`) are
/// the cross-validation suite's working defaults; refusal-class probes
/// where tail-token visibility matters typically raise `top_k` to 100+
/// and lower `p_threshold` to `0.0`.
#[derive(Debug, Clone)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub struct SnapshotOpts {
    /// Top-K cap. Default 20.
    pub top_k: NonZeroUsize,
    /// Floor below which non-argmax candidates are dropped from the
    /// snapshot. The argmax is always retained even if its `p_softmax`
    /// is below this threshold. Default 0.005. Set to `0.0` to disable
    /// filtering.
    pub p_threshold: f32,
    /// Compute full-vocab Shannon entropy (in nats) each capture.
    /// Default `true`.
    pub compute_entropy: bool,
    /// Decode each top-K candidate's piece into [`Snapshot::pieces`].
    /// Default `false`. The predictor does the decoding (the snapshot
    /// itself has no model); cost is one `token_to_piece` per kept
    /// candidate, paid only while a hook asks for it.
    #[cfg_attr(feature = "serde", serde(default))]
    pub decode_pieces: bool,
}

impl Default for SnapshotOpts {
    fn default() -> Self {
        Self {
            top_k: NonZeroUsize::new(20).unwrap(),
            p_threshold: 0.005,
            compute_entropy: true,
            decode_pieces: false,
        }
    }
}

/// A snapshot of the pre-everything candidate distribution, captured
/// before the sampling-mode chain (rep penalty, deny mask, top-K /
/// top-P / mirostat / grammar / ...) consumes the candidates.
///
/// The point of capture is the model's raw softmax — what the model
/// "would have" produced absent any wrapper-side filtering. This is the
/// internal-disposition view that pairs with external behavior in the
/// canary-suite cross-validation methodology.
///
/// See [`Candidates::capture_snapshot`].
///
/// Serializes as `{"top_k": [{"id", "logit", "p", "piece"?}, …],
/// "entropy", "top_k_cumulative_mass"}`: when [`Self::pieces`] is
/// filled, each top-K entry is a [`TopKEntry`] carrying its decoded
/// `piece`, so a consumer can tell what a candidate id spells without
/// the model's vocab.
#[derive(Debug, Clone)]
pub struct Snapshot {
    /// Top-K candidates, sorted by descending `p_softmax`,
    /// post-`p_threshold`. Always non-empty: the argmax is retained
    /// even if below threshold.
    pub top_k: Vec<TokenData>,
    /// Full-vocab Shannon entropy in nats. `None` when
    /// [`SnapshotOpts::compute_entropy`] was `false`.
    pub entropy: Option<f32>,
    /// Sum of `p_softmax` over [`Self::top_k`].
    pub top_k_cumulative_mass: f32,
    /// Decoded piece of each [`Self::top_k`] entry, index-aligned.
    /// `Some` only when [`SnapshotOpts::decode_pieces`] was set and the
    /// capture went through a predictor (which holds the model).
    /// One-shot decoding: a byte-fallback token that is only part of a
    /// codepoint renders as U+FFFD, as [`crate::Model::token_to_piece`]
    /// documents.
    pub pieces: Option<Vec<String>>,
}

/// One top-K candidate with its decoded piece.
///
/// Rows of [`crate::Session::top_k_trace`] (post-grammar, `p: None`)
/// and the wire form of a [`Snapshot`] entry on the probe stream
/// (pre-everything softmax `p`) when [`Snapshot::pieces`] is filled.
/// Serializes the id as `"id"`, the key the probe stream has always
/// used for top-K ids.
#[derive(Debug, Clone, PartialEq)]
#[cfg_attr(feature = "serde", derive(serde::Serialize))]
pub struct TopKEntry {
    /// Vocabulary id.
    #[cfg_attr(feature = "serde", serde(rename = "id"))]
    pub token: Token,
    /// Raw logit from the model (pre-softmax).
    pub logit: f32,
    /// Softmax probability, when the producer has the model's own
    /// distribution (snapshots); `None` for grammar-filtered traces.
    #[cfg_attr(
        feature = "serde",
        serde(skip_serializing_if = "Option::is_none")
    )]
    pub p: Option<f32>,
    /// Decoded string for this token (via [`crate::Model::token_to_piece`]).
    pub piece: String,
}

#[cfg(feature = "serde")]
impl serde::Serialize for Snapshot {
    fn serialize<S: serde::Serializer>(
        &self,
        serializer: S,
    ) -> Result<S::Ok, S::Error> {
        use serde::ser::SerializeStruct as _;

        let mut st = serializer.serialize_struct("Snapshot", 3)?;
        match self.entries() {
            Some(entries) => st.serialize_field("top_k", &entries)?,
            None => st.serialize_field("top_k", &self.top_k)?,
        }
        st.serialize_field("entropy", &self.entropy)?;
        st.serialize_field(
            "top_k_cumulative_mass",
            &self.top_k_cumulative_mass,
        )?;
        st.end()
    }
}

impl Snapshot {
    /// The top-K as [`TopKEntry`] rows with their pieces, when
    /// [`Self::pieces`] is filled.
    pub fn entries(&self) -> Option<Vec<TopKEntry>> {
        let pieces = self.pieces.as_ref()?;
        Some(
            self.top_k
                .iter()
                .zip(pieces)
                .map(|(td, piece)| TopKEntry {
                    token: td.id,
                    logit: td.logit,
                    p: Some(td.p),
                    piece: piece.clone(),
                })
                .collect(),
        )
    }

    /// Fill [`Self::pieces`] by decoding every top-K id with `model`.
    pub fn decode_pieces<M: crate::Model + ?Sized>(&mut self, model: &M) {
        self.pieces = Some(
            self.top_k
                .iter()
                .map(|td| model.token_to_piece(td.id))
                .collect(),
        );
    }

    /// Pre-everything probability of `t`. Returns the captured
    /// `p_softmax` if `t` is in [`Self::top_k`]; `0.0` for tail tokens
    /// (treated as floor — tail-token resolution is expensive noise
    /// and the canary methodology only weights top-K mass).
    pub fn lookup_p(&self, t: Token) -> f32 {
        self.top_k
            .iter()
            .find(|td| td.id == t)
            .map(|td| td.p)
            .unwrap_or(0.0)
    }

    /// Pre-everything 1-indexed rank of `t`. `Some(rank)` if `t` is in
    /// [`Self::top_k`] (rank 1 = argmax); `None` for tail tokens.
    pub fn lookup_rank(&self, t: Token) -> Option<u32> {
        self.top_k
            .iter()
            .position(|td| td.id == t)
            .map(|i| (i as u32) + 1)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_new() {
        let n = NonZeroUsize::new(10).unwrap();
        let candidates = Candidates::new(n.get()).unwrap();
        assert_eq!(candidates.data.len(), n.get());
        assert_eq!(candidates.len(), n);
        assert_eq!(Some(n), candidates.is_sorted().by_id());

        for i in 0..n.get() {
            assert_eq!(candidates[i].id, i as i32);
            assert_eq!(candidates[i].logit, 0.0);
            assert_eq!(candidates[i].p, 0.0);
        }
    }

    #[test]
    fn test_from_vec() {
        // Test with a vector sorted by id
        let v = (0..10)
            .map(|i| TokenData {
                id: i,
                logit: 0.0,
                p: 0.0,
            })
            .collect::<Vec<_>>();
        let candidates = Candidates::from_vec(v);
        assert_eq!(
            candidates.is_sorted().by_id(),
            Some(10.try_into().unwrap())
        );

        // Test with a vector sorted by logit
        let v = (0..10)
            .map(|i| TokenData {
                id: 9 - i,
                logit: -(i as f32),
                p: 0.0,
            })
            .collect::<Vec<_>>();
        let candidates = Candidates::from_vec(v);
        assert_eq!(
            candidates.is_sorted().by_logit(),
            Some(10.try_into().unwrap())
        );

        // Test with a vector that is not sorted
        let v = (0..10)
            .map(|i| TokenData {
                id: 9 - i,
                logit: i as f32,
                p: 0.0,
            })
            .collect::<Vec<_>>();
        let candidates = Candidates::from_vec(v);
        assert_eq!(candidates.is_sorted(), Sorted::Unknown);
    }

    #[test]
    fn test_indexing() {
        let n = 10;
        let mut candidates = Candidates::new(n).unwrap();

        for (i, data) in candidates.data.iter_mut().enumerate().take(n) {
            // we only need to test the id, since the other fields are on the
            // same struct and we're only testing for presence. Unless somehow
            // `new` is broken, this should always be `i`. It is also
            assert_eq!(data.id, i as i32);
        }

        for i in 0..n {
            assert_eq!(candidates[i].id, i as i32);
        }
    }

    #[test]
    fn test_sorted() {
        let n: usize = 10;
        let mut candidates = Candidates::new(n).unwrap();

        for i in 1..n + 1 {
            candidates.data[i - 1].logit = -(i as f32 / n as f32);
        }

        candidates.data.reverse();

        let sorted = candidates.sort(Sorted::ByLogit {
            k: NonZeroUsize::new(3).unwrap(),
        });
        assert_eq!(sorted.len(), NonZeroUsize::new(3).unwrap());

        assert_eq!(sorted[0].logit, -0.1);
        assert_eq!(sorted[1].logit, -0.2);
        assert_eq!(sorted[2].logit, -0.3);
    }

    // Greedy sampling in production is
    // `sort(Sorted::ByLogit { k: 1 })` + truncate. If these tests
    // fail, greedy sampling can pick a non-argmax token — the exact
    // symptom we're hunting in strawberry (cogito picks `letter='a'`
    // where ollama's trace says `'r'` is peaked by ~12 log-probs).

    #[test]
    fn sort_by_logit_finds_argmax_in_middle() {
        // Argmax NOT at position 0 — the case that breaks first if
        // sort has an off-by-one or cmp-direction bug.
        let logits =
            vec![-5.0, -4.0, -3.0, -2.0, -1.0, 0.0, -1.5, -2.5, -3.5, -4.5];
        let c = Candidates::from_logits(logits);
        let sorted = c.sort(Sorted::ByLogit {
            k: NonZeroUsize::new(1).unwrap(),
        });
        assert_eq!(sorted.len().get(), 1);
        assert_eq!(sorted[0].id, 5);
        assert_eq!(sorted[0].logit, 0.0);
    }

    #[test]
    fn sort_by_logit_argmax_at_last_position() {
        let n: usize = 100;
        let mut logits = vec![-1000.0; n];
        logits[n - 1] = 0.0;
        let c = Candidates::from_logits(logits);
        let sorted = c.sort(Sorted::ByLogit {
            k: NonZeroUsize::new(1).unwrap(),
        });
        assert_eq!(sorted[0].id, (n - 1) as i32);
        assert_eq!(sorted[0].logit, 0.0);
    }

    #[test]
    fn sort_by_logit_realistic_strawberry_logprobs() {
        // Shape mirrors ollama's strawberry trace at the letter
        // position: one clear peak, everything else 10+ log-probs
        // behind. If sort can't pick out the obvious winner here,
        // it definitely can't in production.
        let logits = vec![
            -10.54,  // 'R'
            -11.52,  // 's'
            -0.0001, // 'r' — argmax
            -12.19,  // 'a'
            -10.61,  // ' "\\'
            -9.98,   // '","'
            -14.80,  // ' ":'
        ];
        let c = Candidates::from_logits(logits);
        let sorted = c.sort(Sorted::ByLogit {
            k: NonZeroUsize::new(3).unwrap(),
        });
        assert_eq!(sorted[0].id, 2, "argmax must be the -0.0001 peak");
        assert_eq!(sorted[1].id, 5);
        assert_eq!(sorted[2].id, 0);
    }

    #[test]
    fn sort_by_logit_large_vocab_buried_argmax() {
        // Vocab-scale sort with argmax buried at a non-trivial
        // index. Cogito's n_vocab is ~151k; if there's a
        // scale-dependent bug in partial_sort's handling it
        // surfaces here but not in the toy cases above.
        let n: usize = 151_668;
        let argmax_idx: usize = 100_000;
        let mut logits = vec![-50.0; n];
        // Non-trivial noise so the sort can't degenerate into a
        // trivial linear scan.
        for (i, l) in logits.iter_mut().enumerate() {
            if i % 7 == 0 {
                *l = -40.0;
            }
            if i % 13 == 0 {
                *l = -30.0;
            }
        }
        logits[argmax_idx] = 0.0;
        let c = Candidates::from_logits(logits);
        let sorted = c.sort(Sorted::ByLogit {
            k: NonZeroUsize::new(1).unwrap(),
        });
        assert_eq!(sorted[0].id, argmax_idx as i32);
        assert_eq!(sorted[0].logit, 0.0);
    }

    #[test]
    fn greedy_matches_sort_k1() {
        // Parity: sample_token_greedy should pick the same token as
        // sort(ByLogit { k: 1 }). Greedy is the production path in
        // strawberry; if these ever diverge, the diagnostic equates
        // two different things.
        let logits = vec![-12.3, -0.001, -10.5, -8.1, -15.0, -2.4];
        let via_sort =
            Candidates::from_logits(logits.clone()).sort(Sorted::ByLogit {
                k: NonZeroUsize::new(1).unwrap(),
            });
        let via_greedy = Candidates::from_logits(logits).sample_token_greedy();
        assert_eq!(via_sort[0].id, 1);
        assert_eq!(via_greedy.is_one().unwrap().id, 1);
    }

    #[test]
    fn test_iter() {
        let n: usize = 10;
        let mut candidates = Candidates::new(n).unwrap();

        for token in candidates.iter_mut() {
            assert_eq!(token.logit, 0.0);
            token.logit = token.id as f32;
        }

        for data in candidates.iter() {
            assert_eq!(data.logit, data.id as f32);
        }
    }

    #[test]
    fn test_apply_softmax() {
        let n: usize = 10;
        let mut c = Candidates::new(n).unwrap();

        for i in 1..n + 1 {
            c.data[n - i].logit = -(i as f32 / n as f32) + 0.5;
        }

        let c = c.softmax(None);

        // Check sort is by logit
        assert_eq!(
            c.is_sorted(),
            Sorted::ByLogit {
                k: NonZeroUsize::new(n).unwrap()
            }
        );
        for pair in c.data.windows(2) {
            assert!(pair[0].logit >= pair[1].logit);
        }

        // Check that the probabilities sum to 1
        let sum: f64 = c.iter().map(|d| d.p as f64).sum();
        assert_approx_eq!(sum, 1.0, 1e-5);
    }

    #[test]
    fn test_sample_token_greedy() {
        let n: usize = 10;
        let mut c = Candidates::new(n).unwrap();

        for (i, data) in c.data.iter_mut().enumerate().take(n) {
            data.logit = -(i as f32).exp();
        }

        let token = c.sample_token_greedy();
        assert_eq!(token.is_one().unwrap().id, 0);
    }

    #[test]
    fn test_top_p() {
        let n: usize = 10;
        let p: Probability<f64> = 0.5.try_into().unwrap();
        let mut c = Candidates::new(n).unwrap();

        for i in 1..n + 1 {
            c.data[n - i].logit = -(i as f32 / n as f32) + 0.5;
        }

        let tokens = c.top_p(p, 1.try_into().unwrap());
        assert_eq!(tokens.len(), NonZeroUsize::new(3).unwrap());
        assert_approx_eq!(tokens[0].logit, 0.4, 1e-5);
        assert_approx_eq!(tokens[1].logit, 0.3, 1e-5);
        assert_approx_eq!(tokens[2].logit, 0.2, 1e-5);

        let sum: f64 = tokens.iter().map(|d| d.p as f64).sum();
        assert!(sum <= p.into_f());
    }

    #[test]
    fn test_min_p() {
        let n: usize = 10;
        let mut c = Candidates::new(n).unwrap();

        for i in 1..n + 1 {
            c.data[i - 1].logit = -(i as f32 / n as f32);
        }

        let tokens = c.min_p(0.8.try_into().unwrap(), 1.try_into().unwrap());
        assert_eq!(tokens.len(), NonZeroUsize::new(3).unwrap());

        assert_eq!(tokens[0].logit, -0.1);
        assert_eq!(tokens[1].logit, -0.2);
        assert_eq!(tokens[2].logit, -0.3);
    }

    #[test]
    fn test_sample_typical() {
        let n: usize = 10;
        let mut c = Candidates::new(n).unwrap();

        for i in 1..n + 1 {
            c.data[i - 1].logit = -(i as f32 / n as f32);
        }

        let tokens =
            c.locally_typical(0.5.try_into().unwrap(), 1.try_into().unwrap());
        assert_eq!(tokens.len(), NonZeroUsize::new(4).unwrap());

        assert_eq!(tokens[0].logit, -0.1);
        assert_eq!(tokens[1].logit, -0.2);
        assert_eq!(tokens[2].logit, -0.3);
        assert_eq!(tokens[3].logit, -0.4);
    }

    #[test]
    fn test_split_p() {
        let n: usize = 10;
        let mut c = Candidates::new(n).unwrap();

        for data in &mut c.data[0..5] {
            data.logit = -0.1;
        }
        for data in &mut c.data[5..10] {
            data.logit = -0.2;
        }

        let tokens = c.split_p(1.try_into().unwrap(), None);
        assert_eq!(tokens.len(), NonZeroUsize::new(5).unwrap());
        assert_approx_eq!(tokens[0].p, 0.10499584, 1e-5);
        assert_approx_eq!(tokens[4].p, 0.10499584, 1e-5);
    }

    #[test]
    fn test_split_l() {
        let n: usize = 10;
        let mut c = Candidates::new(n).unwrap();

        for data in &mut c.data[0..5] {
            data.logit = -0.1;
        }
        for data in &mut c.data[5..10] {
            data.logit = -0.2;
        }

        let tokens = c.split_l(1.try_into().unwrap(), None);
        assert_eq!(tokens.len(), NonZeroUsize::new(5).unwrap());
        assert_eq!(tokens[0].logit, -0.1);
        assert_eq!(tokens[4].logit, -0.1);
    }

    #[test]
    fn test_apply_entropy() {
        // Invalid-arg early return: logits must be unchanged when min_temp
        // > max_temp (the guard at the top of apply_entropy).
        let n = 5;
        let mut c = Candidates::new(n).unwrap();
        for (i, data) in c.data.iter_mut().enumerate().take(n) {
            data.logit = -(i as f32);
        }
        let original: Vec<f32> = c.iter().map(|d| d.logit).collect();
        let out = c.apply_entropy(2.0, 1.0, 1.0);
        let after: Vec<f32> = out.iter().map(|d| d.logit).collect();
        assert_eq!(original, after, "invalid temp range should no-op");

        // Single-candidate early return: len <= 1 also returns self.
        let c1 = Candidates::new(1usize).unwrap();
        let out1 = c1.apply_entropy(0.5, 2.0, 1.0);
        assert_eq!(out1.len(), NonZeroUsize::new(1).unwrap());

        // Happy path: with a non-uniform distribution and valid temps, the
        // dynamic-temperature rescale must (a) produce a result, (b) preserve
        // the sort order (descending by logit — the method asserts this in
        // debug builds), and (c) leave the top candidate still on top.
        let n = 10;
        let mut c = Candidates::new(n).unwrap();
        for (i, data) in c.data.iter_mut().enumerate().take(n) {
            data.logit = -(i as f32);
        }
        let out = c.apply_entropy(0.5, 2.0, 1.0);
        assert_eq!(out.len(), NonZeroUsize::new(n).unwrap());
        assert!(out
            .iter()
            .zip(out.iter().skip(1))
            .all(|(a, b)| a.logit >= b.logit));
    }

    #[test]
    fn test_temperature() {
        // t == 1.0 is a no-op: logits unchanged, softmax cache preserved.
        let n = 5;
        let mut c = Candidates::new(n).unwrap();
        for (i, data) in c.data.iter_mut().enumerate().take(n) {
            data.logit = -(i as f32);
        }
        let c = c.softmax(None);
        assert!(c.softmax_applied_to.is_some());
        let out = c.temperature(1.0);
        assert!(out.softmax_applied_to.is_some(), "t=1.0 must be a no-op");
        assert!(out
            .iter()
            .zip(out.iter().skip(1))
            .all(|(a, b)| a.logit >= b.logit));

        // t > 0 divides every logit by t, preserves order, and
        // invalidates any applied softmax.
        let expected: Vec<f32> = out.iter().map(|d| d.logit / 2.0).collect();
        let out = out.temperature(2.0);
        let after: Vec<f32> = out.iter().map(|d| d.logit).collect();
        assert_eq!(expected, after);
        assert!(out.softmax_applied_to.is_none());
        assert!(out
            .iter()
            .zip(out.iter().skip(1))
            .all(|(a, b)| a.logit >= b.logit));

        // t <= 0 collapses to greedy: a single candidate, the argmax.
        let n = 5;
        let mut c = Candidates::new(n).unwrap();
        for (i, data) in c.data.iter_mut().enumerate().take(n) {
            data.logit = i as f32; // argmax is id 4
        }
        let out = c.temperature(0.0);
        assert_eq!(out.len(), NonZeroUsize::new(1).unwrap());
        assert_eq!(out.iter().next().unwrap().id, 4);
    }

    #[test]
    fn test_sample_tail_free() {
        // Early return when len <= 2.
        let c2 = Candidates::new(2usize).unwrap();
        let out = c2.tail_free(0.5.try_into().unwrap(), 1.try_into().unwrap());
        assert_eq!(out.len(), NonZeroUsize::new(2).unwrap());

        // Happy path: a distribution with a sharp elbow at index 3 should
        // get truncated after the high-second-derivative region. The
        // min_keep floor guarantees at least 1 token is kept.
        let n = 10;
        let mut c = Candidates::new(n).unwrap();
        // Steep head, flat tail — creates a clear second-derivative peak.
        c.data[0].logit = 5.0;
        c.data[1].logit = 3.0;
        c.data[2].logit = 1.0;
        for data in c.data.iter_mut().take(n).skip(3) {
            data.logit = 0.0;
        }
        let out = c.tail_free(0.3.try_into().unwrap(), 1.try_into().unwrap());
        // At z=0.3 the cumulative second-derivative mass crosses early —
        // result should be strictly smaller than n and preserve ordering.
        assert!(out.len().get() < n);
        assert!(out
            .iter()
            .zip(out.iter().skip(1))
            .all(|(a, b)| a.logit >= b.logit));
    }

    fn snapshot_opts(
        top_k: usize,
        p_threshold: f32,
        compute_entropy: bool,
    ) -> SnapshotOpts {
        SnapshotOpts {
            top_k: NonZeroUsize::new(top_k).unwrap(),
            p_threshold,
            compute_entropy,
            decode_pieces: false,
        }
    }

    /// Without pieces a snapshot serializes as it always has; with
    /// them each top-K entry is a `TopKEntry` row carrying `piece` and
    /// `p`, under the `id` key the probe stream has always used.
    #[cfg(feature = "serde")]
    #[test]
    fn snapshot_serializes_pieces_on_top_k_entries() {
        let cands = Candidates::from_vec(
            (0..4)
                .map(|i| TokenData {
                    id: i,
                    logit: i as f32,
                    p: 0.0,
                })
                .collect(),
        );
        let mut snap = cands.capture_snapshot(&snapshot_opts(2, 0.0, true));
        let bare = serde_json::to_value(&snap).unwrap();
        assert_eq!(bare["top_k"][0]["id"], 3);
        assert!(bare["top_k"][0].get("piece").is_none());
        assert!(bare["top_k"][0]["p"].as_f64().unwrap() > 0.5);

        snap.pieces = Some(vec!["7".to_string(), " 6".to_string()]);
        let with = serde_json::to_value(&snap).unwrap();
        let row = &with["top_k"][1];
        assert_eq!(row["id"], 2);
        assert_eq!(row["piece"], " 6");
        assert_eq!(row["p"], bare["top_k"][1]["p"]);
        assert_eq!(row["logit"], bare["top_k"][1]["logit"]);
        assert_eq!(with["entropy"], bare["entropy"]);
        assert_eq!(
            with["top_k_cumulative_mass"],
            bare["top_k_cumulative_mass"]
        );
        let entries = snap.entries().unwrap();
        assert_eq!(entries[0].token, 3);
        assert_eq!(entries[0].piece, "7");
    }

    #[test]
    fn capture_snapshot_leaves_pieces_to_the_predictor() {
        let cands = Candidates::from_vec(
            (0..3)
                .map(|i| TokenData {
                    id: i,
                    logit: 0.0,
                    p: 0.0,
                })
                .collect(),
        );
        let mut opts = snapshot_opts(2, 0.0, false);
        opts.decode_pieces = true;
        // Candidates hold no model; decoding happens in the predictor.
        assert!(cands.capture_snapshot(&opts).pieces.is_none());
        assert!(cands.capture_snapshot(&opts).entries().is_none());
    }

    #[test]
    fn capture_snapshot_top_k_cap_honored() {
        // 100 logits, decreasing — softmax produces a clean ranking.
        let logits: Vec<f32> = (0..100).map(|i| -(i as f32) * 0.1).collect();
        let c = Candidates::from_logits(logits);

        let snap = c.capture_snapshot(&snapshot_opts(5, 0.0, false));

        assert_eq!(snap.top_k.len(), 5);
        // Sorted descending by p (i.e. ascending by id since logits
        // were monotonically decreasing).
        for w in snap.top_k.windows(2) {
            assert!(w[0].p >= w[1].p, "top_k must be sorted by p desc");
        }
        assert_eq!(snap.top_k[0].id, 0, "argmax has the largest logit");
        // No entropy requested.
        assert!(snap.entropy.is_none());
    }

    #[test]
    fn capture_snapshot_threshold_drops_tail_keeps_argmax() {
        // Spike at index 0, tiny mass elsewhere — high threshold
        // should drop everything but the argmax.
        let mut logits: Vec<f32> = vec![0.0; 50];
        logits[0] = 20.0;
        let c = Candidates::from_logits(logits);

        let snap = c.capture_snapshot(&snapshot_opts(20, 0.5, false));
        assert_eq!(snap.top_k.len(), 1);
        assert_eq!(snap.top_k[0].id, 0);

        // Now a degenerate flat distribution — threshold above every
        // p, but the argmax is *still* retained.
        let logits: Vec<f32> = vec![0.0; 50];
        let c = Candidates::from_logits(logits);
        let snap = c.capture_snapshot(&snapshot_opts(20, 0.5, false));
        assert_eq!(
            snap.top_k.len(),
            1,
            "argmax must be retained even when below threshold"
        );
    }

    #[test]
    fn capture_snapshot_cumulative_mass_matches_sum() {
        let logits: Vec<f32> = (0..32).map(|i| -(i as f32) * 0.05).collect();
        let c = Candidates::from_logits(logits);
        let snap = c.capture_snapshot(&snapshot_opts(8, 0.0, false));
        let sum: f32 = snap.top_k.iter().map(|td| td.p).sum();
        assert!(
            (snap.top_k_cumulative_mass - sum).abs() < 1e-6,
            "cumulative_mass {} != sum of p {}",
            snap.top_k_cumulative_mass,
            sum,
        );
    }

    #[test]
    fn capture_snapshot_entropy_uniform_and_one_hot() {
        // Uniform distribution → entropy = ln(V).
        let v = 64usize;
        let logits: Vec<f32> = vec![0.0; v];
        let c = Candidates::from_logits(logits);
        let snap = c.capture_snapshot(&snapshot_opts(v, 0.0, true));
        let h = snap.entropy.expect("entropy requested");
        let expected = (v as f32).ln();
        assert!(
            (h - expected).abs() < 1e-3,
            "uniform entropy {} != ln(V) {}",
            h,
            expected,
        );

        // One-hot (sharp spike) → entropy ≈ 0.
        let mut logits: Vec<f32> = vec![-50.0; v];
        logits[0] = 50.0;
        let c = Candidates::from_logits(logits);
        let snap = c.capture_snapshot(&snapshot_opts(v, 0.0, true));
        let h = snap.entropy.expect("entropy requested");
        assert!(h < 1e-3, "one-hot entropy {} should be near 0", h);
    }

    #[test]
    fn capture_snapshot_compute_entropy_false_yields_none() {
        let logits: Vec<f32> = (0..16).map(|i| -(i as f32)).collect();
        let c = Candidates::from_logits(logits);
        let snap = c.capture_snapshot(&snapshot_opts(4, 0.0, false));
        assert!(snap.entropy.is_none());
    }

    #[test]
    fn capture_snapshot_borrow_is_state_pure() {
        let logits: Vec<f32> = (0..32).map(|i| -(i as f32) * 0.1).collect();
        let c = Candidates::from_logits(logits);
        let sort_before = c.sort_state;
        let softmax_before = c.softmax_applied_to;

        let _ = c.capture_snapshot(&snapshot_opts(8, 0.0, true));

        assert_eq!(c.sort_state, sort_before, "sort state must not change");
        assert_eq!(
            c.softmax_applied_to, softmax_before,
            "softmax cache must not change",
        );
        // p field on the original Candidates was 0.0 from from_logits;
        // capture must not have touched it.
        for td in c.iter() {
            assert_eq!(td.p, 0.0, "Candidates::data.p must remain untouched");
        }
    }

    #[test]
    fn snapshot_lookup_p_and_rank() {
        let logits: Vec<f32> = (0..16).map(|i| -(i as f32) * 0.5).collect();
        let c = Candidates::from_logits(logits);
        let snap = c.capture_snapshot(&snapshot_opts(4, 0.0, false));

        // Token 0 is argmax (largest logit) → rank 1, p > 0.
        assert_eq!(snap.lookup_rank(0), Some(1));
        assert!(snap.lookup_p(0) > 0.0);

        // A token outside top_k → rank None, p == 0.0.
        assert_eq!(snap.lookup_rank(15), None);
        assert_eq!(snap.lookup_p(15), 0.0);
    }
}
