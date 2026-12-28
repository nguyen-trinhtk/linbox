/* linbox/blackbox/butterfly.inl
 * Copyright (C) 1999-2001 William J Turner,
 *               2001 Bradford Hovinen
                 2015 reorg bds
 *
 * Written by William J Turner <wjturner@math.ncsu.edu>,
 *            Bradford Hovinen <hovinen@cis.udel.edu>
 *
 * -----------------------------------------------------------
 * 2002-09-26  Bradford Hovinen  <bghovinen@math.uwaterloo.ca>
 *
 * Refactoring: The switch object now only contains the information necessary
 * for a single 2x2 block. The butterfly black box maintains a vector of switch
 * objects that it keeps in parallel with its vector of indices. There is a new
 * lightweight class, called a SwitchFactory, that constructs switches on the
 * fly. It is defined individually for each switch type, and a instance thereof
 * is passed to the butterfly, which then uses it to construct its vector.
 *
 * This eliminates two problems: first, because switch objects are constructed
 * by the butterfly itself, there is no need to know a priori the length of the
 * vector of indices. Second, the switch object itself becomes simpler, as it
 * need only be responsible for a single 2x2 block.
 *
 * -----------------------------------------------------------
 *
 *
 * ========LICENCE========
 * This file is part of the library LinBox.
 *
 * LinBox is free software: you can redistribute it and/or modify
 * it under the terms of the  GNU Lesser General Public
 * License as published by the Free Software Foundation; either
 * version 2.1 of the License, or (at your option) any later version.
 *
 * This library is distributed in the hope that it will be useful,
 * but WITHOUT ANY WARRANTY; without even the implied warranty of
 * MERCHANTABILITY or FITNESS FOR A PARTICULAR PURPOSE.  See the GNU
 * Lesser General Public License for more details.
 *
 * You should have received a copy of the GNU Lesser General Public
 * License along with this library; if not, write to the Free Software
 * Foundation, Inc., 51 Franklin Street, Fifth Floor, Boston, MA  02110-1301  USA
 * ========LICENCE========
 *
 */

#ifndef __LINBOX_butterfly_INL
#define __LINBOX_butterfly_INL

#include <algorithm>
#include <cstring>
#include <type_traits>
#include <vector>
#include "linbox/blackbox/blackbox-interface.h"
#include "linbox/vector/vector-domain.h"
#include "linbox/field/hom.h"

/** @file blackbox/butterfly.inl
 *
 * First linbox block: butterfly method implementations
 * Second LinBox block: butterfly switch and switch factory impls.
 *
 */
namespace LinBox
{
	namespace Protected
	{
	
// Use compiler's built-in shuffle
#if defined(__clang__) || (defined(__GNUC__) && __GNUC__ >= 12)
#define __LINBOX_BUTTERFLY_SHUFFLEVECTOR // __builtin_shufflevector
#elif defined(__GNUC__) && !defined(__INTEL_COMPILER)
#define __LINBOX_BUTTERFLY_SHUFFLE // older GCC: __builtin_shuffle
#endif

// Bytes per SIMD register (0 if scalar)
#if !defined(__LINBOX_BUTTERFLY_SHUFFLEVECTOR) && !defined(__LINBOX_BUTTERFLY_SHUFFLE)
		// No builtin shuffle intrinsics
		const int butterflySimdBytes = 0;
#elif defined(__AVX512F__)
		const int butterflySimdBytes = 64;
#elif defined(__AVX2__)
		const int butterflySimdBytes = 32;
#elif defined(__SSE2__) || defined(__ARM_NEON)
		const int butterflySimdBytes = 16;
#else
		const int butterflySimdBytes = 0;
#endif


		template <class Element>
		struct ButterflyVL {
			// Number of elements per SIMD register
			static const int value = (
				std::is_arithmetic<Element>::value // built-in numeric type (e.g. not GMP types)
				&& butterflySimdBytes > 0 // has SIMD
				&& sizeof(Element) <= 8 // element at most 64bit
			) ? butterflySimdBytes / (int)sizeof(Element) : 1;
		};

		// Compiled: lanes (0, 1, 2, ...., N-1) by recursion 
		template <int... I> struct Lanes {}; // List of lanes
		template <int N, int... I> struct MakeLanes : MakeLanes<N - 1, N - 1, I...> {}; // Recurse
		template <int... I> struct MakeLanes<0, I...> { typedef Lanes<I...> type; }; // Base case

		/* Shuffling
		 *
		 * In the low levels (stride S < VL), the lo and hi entries of the switches are
		 * interleaved in y, so one register holds a mix of both. To let the compiler
		 * auto-vectorize the switches:
		 *   1. deinterleave: y -> one register of only lo, one of only hi
		 *   2. apply the switches
		 *   3. interleave: put lo and hi back in their places in y
		 */
		template <class Element, int S, int VL = ButterflyVL<Element>::value>
		struct ButterflyShuffle {
			typedef Element Reg __attribute__((vector_size(VL*sizeof(Element))));
			typedef typename MakeLanes<VL>::type All;

			static void deinterleave(const Element *y, Element *lo, Element *hi) {
				deinterleave_(y, lo, hi, All());
			}
			static void interleave(Element *y, const Element *lo, const Element *hi) {
				interleave_(y, lo, hi, All());
			}

		private:
			// Position of lo/hi of i-th switch
			static constexpr int loPos(int i) { return (i / S) * (2 * S) + i % S; }
			static constexpr int hiPos(int i) { return loPos(i) + S; }
			// Which i-th switch does the position belongs to
			static constexpr int switchAt(int p) { return (p / (2 * S)) * S + p % S; }
			static constexpr bool isHi(int p) { return p % (2 * S) >= S; } // is position a hi or a lo
			// for interleaving
			static constexpr int source(int p) { 
				return isHi(p) ? (VL + switchAt(p)) : switchAt(p); 
			}

			// Pick positions P of (a, b)
			template <int... P>
			static Reg shuffle(const Reg &a, const Reg &b)
			{
#if defined(__LINBOX_BUTTERFLY_SHUFFLE)
				typedef decltype(a == b) Mask; // signed ints of sizeof(Element)
				return __builtin_shuffle(a, b, Mask{P...});
#else
				return __builtin_shufflevector(a, b, P...);
#endif
			}

			template <int... I>
			static void deinterleave_(const Element *y, Element *lo, Element *hi, Lanes<I...>)
			{
				Reg y1, y2;
				std::memcpy(&y1, y, sizeof(Reg));
				std::memcpy(&y2, y + VL, sizeof(Reg));
				const Reg l = shuffle<loPos(I)...>(y1, y2);
				const Reg h = shuffle<hiPos(I)...>(y1, y2);
				std::memcpy(lo, &l, sizeof(Reg));
				std::memcpy(hi, &h, sizeof(Reg));
			}

			template <int... I>
			static void interleave_(Element *y, const Element *lo, const Element *hi, Lanes<I...>)
			{
				Reg l, h;
				std::memcpy(&l, lo, sizeof(Reg));
				std::memcpy(&h, hi, sizeof(Reg));
				const Reg y1 = shuffle<source(I)...>(l, h);
				const Reg y2 = shuffle<source(VL + I)...>(l, h);
				std::memcpy(y, &y1, sizeof(Reg));
				std::memcpy(y + VL, &y2, sizeof(Reg));
			}
		};

		// Scalar (no SIMD): empty
		template <class Element, int S>
		struct ButterflyShuffle<Element, S, 1> {
			static void deinterleave(const Element *, Element *, Element *) {}
			static void interleave(Element *, const Element *, const Element *) {}
		};
#undef __LINBOX_BUTTERFLY_SHUFFLEVECTOR
#undef __LINBOX_BUTTERFLY_SHUFFLE
	}

	// Multiplication methods: axpyin does r += w * x, with pw = precompute(w)

	// Regular mul
	template <class Field>
	struct PlainMul {
		typedef typename Field::Element Element;
		const Field f;

		explicit PlainMul(const Field &F) : f(F) {}
		bool usable() const { return false; } // nothing to precompute
		Element precompute(Element &w) const { return w; }
		void axpyin(Element &r, const Element &w, const Element &x, const Element &) const { f.axpyin(r, w, x); }
		void addin(Element &r, const Element &x) const { f.addin(r, x); }
	};

	// Shoup-Barrett mul
	// Precompute pw = floor(w 2^m / p)
	template <class Field>
	struct ShoupMul {
		typedef typename Field::Element Element;
		typedef typename Field::Residu_t Residu_t;
		typedef typename Field::Compute_t Compute_t;
		static const int m = 4 * sizeof(Compute_t);
		const Field f;

		explicit ShoupMul(const Field &F) : f(F) {}
		bool usable() const { return f.characteristic() < (Compute_t(1) << (m - 1)); }
		Element precompute(Element &w) const
		{
			f.reduce(w); // a rebound weight may be >= p
			Compute_t q;
			f.precomp_b(q, w);
			return (Element)(Residu_t)q;
		}
		void axpyin(Element &r, const Element &w, const Element &x, const Element &pw) const
		{ f.axpyin_precomp_b(r, x, w, (Compute_t)(Residu_t)pw); }
		void addin(Element &r, const Element &x) const { f.add_precomp(r, r, x); }
	};

	// Montgomery mul
	// Precompute: pw = w 2^m mod p
	template <class Field>
	struct MontgomeryMul {
		typedef typename Field::Element Element;
		typedef typename Field::Residu_t Residu_t;
		typedef typename std::make_unsigned<typename Field::Compute_t>::type U;
		static const int m = 4 * sizeof(U);
		static const U low = (U(1) << m) - 1;
		Residu_t p, nim; // nim = -1/p mod 2^m

		explicit MontgomeryMul(const Field &F) : p((Residu_t)F.characteristic())
		{
			uint64_t inv = p; // 1/p by Newton's iteration
			for (int i = 0; i < 5; ++i)
				inv *= 2 - p * inv;
			nim = (Residu_t)((0 - inv) & low);
		}
		bool usable() const { return p % 2 == 1 && p < (U(1) << (m - 1)); }
		Element precompute(Element &w) const
		{
			w = (Element)((Residu_t)w % p); // a rebound weight may be >= p
			return (Element)(((U)w << m) % p);
		}
		void axpyin(Element &r, const Element &, const Element &x, const Element &pw) const
		{
			const U t = (U)x * (U)pw;
			const U q = (t * nim) & low;
			addin(r, (Element)reduce((Residu_t)((t + q * p) >> m)));
		}
		void addin(Element &r, const Element &x) const { r = (Element)reduce((Residu_t)r + (Residu_t)x); }
		// [0, 2p) -> [0, p)
		Residu_t reduce(Residu_t a) const
		{
			const Residu_t b = a - p;
			return b < a ? b : a;
		}
	};

	// Implementation of Butterfly methods

	template <class Field, class Switch, template <class> class Mul>
	inline Butterfly<Field, Switch, Mul>::Butterfly (const Field &F, size_t n, typename Switch::Factory &factory) :
		_field (&F), _VD (F), _n (n)
	{
		// Truncated Fourier transform (TFT) network
		size_t N = 1;
		while (N < _n)
			N <<= 1; // next power-of-two
		for (size_t s = 1; s < N; s <<= 1)
			for (size_t a = N - _n; a < N; ++a)
				if (!(a & s))
					_w.push_back (factory.makeSwitch ().getData ());
		precompute();
	}

	template <class Field, class Switch, template <class> class Mul>
	inline void Butterfly<Field, Switch, Mul>::precompute()
	{
		const Mul<Field> mul(field());
		_pw.clear();
		if (mul.usable())
			for (size_t i = 0; i < _w.size(); ++i)
				_pw.push_back(mul.precompute(_w[i]));
	}

	template <class Field, class Switch, template <class> class Mul>
	template <bool T, class M>
	inline void Butterfly<Field, Switch, Mul>::exchange(const M &f, Element &x, Element &y, const Element &a, const Element &pa)
	{
		Element u = x, v = y; // capture by values
		if (!T) {
			f.axpyin(u, a, v, pa);
			f.addin (v, u);
		}
		else {
			f.addin (u, v);
			f.axpyin(v, a, u, pa);
		}
		x = u;
		y = v;
	}

	template <class Field, class Switch, template <class> class Mul>
	template <bool T, int S, class M>
	inline void Butterfly<Field, Switch, Mul>::level(const M &mul, Element * __restrict y, const Element *&weights, const Element *&precomps, int n, int stride)
	{
		const M f(mul); // register caching
		const int s = S > 0 ? S : stride;
		const int head = n % (2 * s);        // entries at the start that do not fill 2s
		const int k = std::max (head - s, 0); // switches among them
		int left = n - head;
		if (T) { // reversed traversal order
			weights -= k + left / 2;
			precomps -= k + left / 2;
		}
		const Element * __restrict w = weights; // local copy: the compiler knows w does not overlap y
		const Element * __restrict pw = precomps;
		for (int t = 0; t < k; t++)
			exchange<T>(f, y[t], y[t + s], w[t], pw[t]);
		y += head;
		w += k;
		pw += k;
	
		const int VL = Protected::ButterflyVL<Element>::value;
		const bool shuffled = (S > 0) && (S <= VL) && (VL > 1);
		if (shuffled) {
			// level needs shuffling
			typedef Protected::ButterflyShuffle<Element, (shuffled ? S : 1)> Shuffle;
			const int pairs = left / (2 * VL); // pairs of registers
			
			for (int j = 0; j < pairs; j++) {
				Element lo[VL], hi[VL];
				Shuffle::deinterleave(y, lo, hi);
				for (int i = 0; i < VL; i++)
					// now autovectorized
					exchange<T>(f, lo[i], hi[i], w[i], pw[i]);
				Shuffle::interleave(y, lo, hi);
				// advance
				y += 2 * VL;
				w += VL;
				pw += VL;
			}
			left %= 2 * VL; // too few to fill a pair
		}

		for (; left > 0; left -= 2 * s) {
#pragma GCC unroll 16
			for (int t = 0; t < s; t++)
				exchange<T>(f, y[t], y[s + t], w[t], pw[t]);
			y += 2 * s;
			w += s;
			pw += s;
		}
		if (!T) { // advance weights
			weights = w;
			precomps = pw;
		}
	}

	template <class Field, class Switch, template <class> class Mul>
	template <bool T, class M, class OutVector, class InVector>
	inline OutVector& Butterfly<Field, Switch, Mul>::run(const M &mul, OutVector& y, const InVector& x) const
	{
		// no switches (n <= 1): identity
		if (_w.empty()) { 
			_VD.copy (y, x);
			return y;
		}

		std::vector<Element> b (x.begin (), x.end ()); // contiguous buffer; y may be strided
		const int n = (int) _n;
		int N = 1;
		while (N < n)
			N <<= 1; // next power-of-two
		const Element *w = _w.data () + (T ? _w.size () : 0);
		const Element *pw = _pw.empty() ? w : _pw.data() + (T ? _pw.size() : 0);
		Element *p = b.data ();

		if (!T) {
			// levels that need shuffling
			level<T, 1>(mul, p, w, pw, n);
			level<T, 2>(mul, p, w, pw, n);
			level<T, 4>(mul, p, w, pw, n);
			level<T, 8>(mul, p, w, pw, n);
			// levels with no shuffling
			for (int s = 16; s < N; s <<= 1)
				level<T>(mul, p, w, pw, n, s);
		}
		else {
			for (int s = N / 2; s >= 16; s >>= 1)
				level<T>(mul, p, w, pw, n, s);
			level<T, 8>(mul, p, w, pw, n);
			level<T, 4>(mul, p, w, pw, n);
			level<T, 2>(mul, p, w, pw, n);
			level<T, 1>(mul, p, w, pw, n);
		}

		std::copy (b.begin (), b.end (), y.begin ());
		return y;
	}

	template <class Field, class Switch, template <class> class Mul>
	template<class OutVector, class InVector>
	inline OutVector& Butterfly<Field, Switch, Mul>::apply (OutVector& y, const InVector& x) const
	{
		if (_pw.empty())
			return run<false>(PlainMul<Field>(field()), y, x);
		return run<false>(Mul<Field>(field()), y, x);
	}

	template <class Field, class Switch, template <class> class Mul>
	template <class OutVector, class InVector>
	inline OutVector& Butterfly<Field, Switch, Mul>::applyTranspose (OutVector& y, const InVector& x) const
	{
		if (_pw.empty())
			return run<true>(PlainMul<Field>(field()), y, x);
		return run<true>(Mul<Field>(field()), y, x);
	}

// Disabled by the TFT butterfly change
#if 0
	inline std::vector<bool> setButterfly (const std::vector<bool>& x,
					       size_t j)
	{
		size_t n = x.size ();

		commentator().start ("Setting butterfly switches", "setButterfly");

		std::ostream &report = commentator().report (Commentator::LEVEL_NORMAL, INTERNAL_DESCRIPTION);

		report << "Called set switches with vector of size " << n
		<< " and offset " << j << std::endl;

		// return empty vector if zero or one elements in x because
		// no switching will be done.
		if (x.size () <= 1) {
			commentator().indent (report);
			report << "No switches needed. Returning with empty vector." << std::endl;

			commentator().stop ("done");
			return std::vector<bool> ();
		}

		commentator().indent (report);
		report << "Counting the number of switches that exist." << std::endl;

		// break inputs into groups of size powers of 2.
		// calculate size of groups, and powers of 2 that give sizes
		// store these values in vectors n and l, respectively
		std::vector<size_t> l_vec, n_vec;

		for (size_t value (n), l_p (0), n_p (1);
		     n_p != 0;
		     value >>= 1, ++l_p, n_p <<= 1)
		{
			commentator().indent (report);
			report << "  looping at value = " << value
			<< ", l_p = " << l_p
			<< ", n_p = " << n_p << std::endl;

			if (value & 1) {
				l_vec.push_back (l_p);
				n_vec.push_back (n_p);

				commentator().indent (report);
				report << "    inserted value = " << value
				<< ", l_p = " << l_p
				<< ", n_p = " << n_p << std::endl;
			}
		}

		// Calculate total number of switches required
		size_t s (0);

		for (size_t ii = 0; ii < n_vec.size (); ++ii)
			s += n_vec[ii] * l_vec[ii] / 2;

		for (size_t ii = 0; ii < n_vec.size () - 1; ++ii)
			for (size_t jj = 0; jj <= ii; ++jj)
				s += n_vec[jj];

		commentator().indent (report);
		report << "There are a total of " << s << " switches" << std::endl;

		// Set largest power of 2 in decomposition of n = x.size ()
		size_t n_p (*n_vec.rbegin ());

		commentator().indent (report);
		report << "Found largest power of 2 in decomposition of " << n
		<< " as n_p = " << n_p << std::endl;

		if ( (n != n_p) && (j != 0) ) {
			commentator().indent (report);
			report << "Non-zero offset " << j
			<< " used with non-power size."
			<< "Offset reset to zero." << std::endl;

			j = 0;
		}
		else
			j %= n;

		if (n == n_p) {
			n_p /= 2;	  // >> is not portable!

			commentator().indent (report);
			report << "n = " << n << " is a power of two.  "
			<< "Resetting n_p to be half of n: n_p = " << n_p << std::endl;
		}

		// count true elements not in largest power of 2 block
		size_t r_1(0);

		for (std::vector<bool>::const_iterator iter = x.begin ();
		     iter != x.begin () + (ptrdiff_t)(n - n_p);
		     ++iter)
			if (*iter) ++r_1;

		// count total number of true elements in x.
		size_t r (r_1);

		for (std::vector<bool>::const_iterator iter = x.begin () + (ptrdiff_t)(n - n_p);
		     iter != x.end ();
		     ++iter)
			if (*iter) ++r;

		commentator().indent (report);
		report << "The vector x will be broken into two sub-vectors,"
		<< "x_1 = x[0,...," << n - n_p - 1 << "] and x_2 = x["
		<< n - n_p << ",...," << n - 1 << "]."
		<< "There are a total of " << r << " true Elements in x, "
		<< r_1 << " of which occured in the first sub-vector."
		<< "The output vector will have " << s << " entries and will"
		<< "switch the true Elements of x into a contiguous block"
		<< "[" << j << "," << j + r
		<< ") = [" << j << "," << j + r - 1<< "]." << std::endl;

		if (r == 0) {
			commentator().indent (report);
			report << "There are no true Elements in x, so the recursion is"
			<< "being broken and a vector of false flags returned." << std::endl;

			commentator().stop ("done");
			return std::vector<bool> (s, false);
		}
		else if (r == n) {
			commentator().indent (report);
			report << "There are no false Elements in x, so the recursion is"
			<< "being broken and a vector of false flags returned." << std::endl;

			commentator().stop ("done");
			return std::vector<bool> (s, false);
		}

		// Calculate where the true elements are supposed to end up
		// Here, they will be in a contiguous block starting after the
		// offset.  s_1 are the true elements after the offset and in the first
		// sub-group, s_2 are the ones in the second sub group, and s_3 are the
		// elements that wrap around to the beginning.  s_1 and s_3 cannot both
		// be non-zero unless s_2 == n_p.  (I.e., the second group is full.)
		// Also, because for n != 2 n_p the offset is zero, in that case
		// s_3 must be zero.  Any of them may be zero if the corrsponding block
		// is empty.
		// s_2 is only used for tracing the program, so it is not always computed.

		size_t s_1;

		if (j < n - n_p) {
			if (j + r < n - n_p)
				s_1 = r;
			else
				s_1 = n - n_p - j;
		}
		else
			s_1 = 0;

		size_t s_2 = 0;

		if (commentator().isPrinted (Commentator::LEVEL_NORMAL, INTERNAL_DESCRIPTION)) {
			if (j + r < n - n_p)
				s_2 = 0;
			else {
				if (j + r < n)
					s_2 = j + r;
				else
					s_2 = n;

				if (j < n - n_p)
					s_2 -= (n - n_p);
				else
					s_2 -= j;
			}
		}

		size_t s_3 = ((j + r) > n) ? j + r - n : 0;

		commentator().indent (report);
		report << "The number of Elements in each of the three blocks of "
		<< "true Elements in the end result are"
		<< "s_1 = " << s_1
		<< ", s_2 = " << s_2
		<< ", and s_3 = " << s_3 << "." << std::endl;

		// Create empty vector for output. y_temp is used to retrieve output
		// from recursion before inserting into output.
		std::vector<bool> y_1, y_2, y_3 = std::vector<bool> (n - n_p, false);

		if ((s_1 + s_3) == r_1) {
			commentator().indent (report);
			report << "Case I: s_1 + s_3 == r_1 and s_2 == r - r_1."
			<< "No Elements are moved between the two sub-vectors." << std::endl;

			if (j < (n - n_p)) {
				commentator().indent (report);
				report << "  A: j < (n - n_p).  j_1 = j = " << j << ", j_2 = 0";

				y_1 = setButterfly (std::vector<bool>(x.begin (), x.begin () + (ptrdiff_t)(n - n_p)), j);
				y_2 = setButterfly (std::vector<bool>(x.begin () + (ptrdiff_t)(n - n_p), x.end ()), 0);

			}
			else {
				commentator().indent (report);
				report << "  A: j >= (n - n_p).  j_1 = 0, j_2 = j - (n - n_p) = "
				<< j - (n - n_p) << std::endl;

				// This case cannot occur for n != 2*n_p because j != 0

				y_1 = setButterfly (std::vector<bool>(x.begin (), x.begin () + (ptrdiff_t)(n - n_p)), 0);
				y_2 = setButterfly (std::vector<bool>(x.begin () + (ptrdiff_t)(n - n_p), x.end ()), j - (n - n_p));
			}
		}
		else if ((s_1 + s_3) > r_1) {
			commentator().indent (report);
			report << "Case II: s_1 + s_3 > r_1 and s_2 < r - r_1."
			<< "Elements are moved from the right sub-vector to the left." << std::endl;

			// This means that s_2 < n_p, so either s_1 = 0 or s_3 = 0 (or both).

			if (j < (n - n_p)) {
				commentator().indent (report);
				report << "  A: j < (n - n_p).  j_1 = j, j_2 = 2*n_p + j + r_1 - n = "
				<< 2*n_p + j + r_1 - n << std::endl;

				// In this case, s_1 > 0, so s_3 = 0, and wrap-around cannot occur.

				y_1 = setButterfly (std::vector<bool>(x.begin (), x.begin () + (ptrdiff_t)(n - n_p)), j);
				y_2 = setButterfly (std::vector<bool>(x.begin () + (ptrdiff_t)(n - n_p), x.end ()), 2*n_p + j + r_1 - n);

				for (std::vector<bool>::iterator iter = (y_3.begin () + (ptrdiff_t)(j + r_1));
				     iter != (y_3.begin () + (ptrdiff_t)(n - n_p));
				     ++iter)
					*iter = true;
			}
			else {
				commentator().indent (report);
				report << "  A: j >= (n - n_p).  j_1 = j + r - n - r_1 = "
				<< j + r - n - r_1 << ", j_2 = j - (n - n_p) = "
				<< j - (n - n_p) << std::endl;

				// In this case, s_1 = 0, so s_3 >= 0, and wrap-around may occur.
				// This case cannot occur for n != 2*n_p because j != 0.

				y_1 = setButterfly (std::vector<bool>(x.begin (), x.begin () + (ptrdiff_t)(n - n_p)), j + r - n - r_1);
				y_2 = setButterfly (std::vector<bool>(x.begin () + (ptrdiff_t)(n - n_p), x.end ()), j - (n - n_p));

				for (std::vector<bool>::iterator iter = y_3.begin ();
				     iter != (y_3.begin () + (ptrdiff_t)(j + r - n - r_1));
				     ++iter)
					*iter = true;
			}
		}
		else if ((s_1 + s_3) < r_1) {
			commentator().indent (report);
			report << "Case III: s_1 + s_3 < r_1 and s_2 > r - r_1."
			<< "Elements are moved from the left sub-vector to the right." << std::endl;

			// This case also means that s_1 + s_3 < n - n_p, or the contiguous
			// block cannot encompass the entire first sub-vector.  For this
			// reason, this case is not considered when n != 2*n_p (when j = 0).

			if (j < (n - n_p)) {
				commentator().indent (report);
				report << "  A: j < (n - n_p).  j_1 = j = " << j
				<< ", j_2 = j + r_1 - n + n_p = " << j + r_1 - n + n_p << std::endl;
				// In this case, s_1 > 0, so s_3 = 0, and wrap-around cannot occur.

				y_1 = setButterfly (std::vector<bool>(x.begin (), x.begin () +(ptrdiff_t) (n - n_p)), j);
				y_2 = setButterfly (std::vector<bool>(x.begin () +(ptrdiff_t) (n - n_p), x.end ()), j + r_1 - n + n_p);

				for (std::vector<bool>::iterator iter = (y_3.begin () +(ptrdiff_t) s_3);
				     iter != (y_3.begin () + (ptrdiff_t)(j + r_1 - n + n_p));
				     ++iter)
					*iter = true;
			}
			else {
				commentator().indent (report);
				report << "  A: j >= (n - n_p).  j_1 = j + r - n_p - r_1 = "
				<< j + r - n_p - r_1 << ", j_2 = j - (n - n_p) = "
				<< j - (n - n_p) << std::endl;

				// In this case, s_1 = 0, so s_3 >= 0, and wrap-around may occur.
				// This case cannot occur for n != 2*n_p because j != 0.

				y_1 = setButterfly (std::vector<bool>(x.begin (), x.begin () + (ptrdiff_t)(n - n_p)), j + r - n_p - r_1);
				y_2 = setButterfly (std::vector<bool>(x.begin () + (ptrdiff_t)(n - n_p), x.end ()), j - (n - n_p));

				for (std::vector<bool>::iterator iter (y_3.begin () + (ptrdiff_t)(j + r - n_p - r_1));
				     iter != (y_3.begin () + (ptrdiff_t)(n - n_p));
				     ++iter)
					*iter = true;
			}
		}

		// Create output vector.
		std::vector<bool> y (y_1);
		y.insert (y.end (), y_2.begin (), y_2.end ());
		y.insert (y.end (), y_3.begin (), y_3.end ());

		commentator().indent (report);
		report << "The output vector for n = " << n << " has " << y.size ()
		<< " entries."
		<< "  " << y_1.size () << " from the first sub-vector"
		<< "  " << y_2.size () << " from the second sub-vector"
		<< "  " << y_3.size () << " from recombining the two"
		<< "And the output vector y is:"
		<< "-------------------------- " << std::endl;

		for (size_t i = 0; i < y.size (); ++i) {
			commentator().indent (report);
			report << "  " << i << ": " << y[i] << std::endl;
		}

		commentator().indent (report);
		report << "-------------------------- " << std::endl;

		commentator().stop ("done");

		return y;

	} // std::vector<bool> setButterfly (const std::vector<bool>& x, size_t j)
#endif

	//@}

    // Begin cekstv switch

	template <class Field> class CekstvSwitchFactory;

	template <class Field>
	class CekstvSwitch {
	public:

		/// Typedef
		typedef typename Field::Element Element;
		typedef CekstvSwitch<Field> Self_t;
		typedef CekstvSwitchFactory<Field> Factory;

		CekstvSwitch () {}

		/** Constructor from a field and a field element.
		 * @param a vector of switches
		 */
		CekstvSwitch (const typename Field::Element &a) :
		       	_a (a)
		{}

		/** Destructor.
		*/
		~CekstvSwitch () {}

		template<typename _Tp1>
		struct rebind
		{
			typedef CekstvSwitch<_Tp1> other;

			// special rebind operator() with two fields,
			// indeed local field is not stored in the switch
			void operator() (other & Ap, const Self_t& A, const _Tp1& T, const Field& F) {
				Hom<Field, _Tp1>(F,T).image(Ap.getData(), A.getData());
			}
		};

		typename Field::Element& getData() { return _a; }
		const typename Field::Element& getData() const { return _a; }


	private:

		// Parameter of this 2x2 block
		typename Field::Element _a;
	};

	template <class Field>
	class CekstvSwitchFactory {
	public:
		/** Constructor from an STL vector of bools
		*/
		CekstvSwitchFactory (typename Field::RandIter r) :
		       	_r (r)
		{}

		/** Construct and return a boolean switch object
		*/
		CekstvSwitch<Field> makeSwitch ()
		{ typename Field::Element a; return CekstvSwitch<Field> (_r.random (a)); }

	private:

		typename Field::RandIter _r;
	};

// End cekstv switch
// Disabled by the TFT butterfly change
#if 0
// Begin boolean switch

	class BooleanSwitchFactory;

	/** Boolean switch object.
	 * This is a switch predicate object that is applied
	 * to two references to elements to switch them as needed
	 * by the \ref Butterfly\ Switching\ Network\ BlackBox\ Matrix\ Object.
	 */
	class BooleanSwitch {
	public:

		typedef BooleanSwitch Self_t;
		typedef BooleanSwitchFactory Factory;

		/** Constructor from an STL vector of booleans.
		 * The switch is applied using the vector of booleans.
		 * A true value means to swap the two elements, and a false
		 * value means not to.
		 * The apply function starts at the beginning of the vector moving
		 * forward through it, and applyTranspose function starts at the end
		 * moving backwards.  Both repeat the vector after they pass through it.
		 * @param s vector of switches
		 */
		BooleanSwitch (const bool s) :
		       	_s (s)
		{}

		/** Destructor.
		*/
		~BooleanSwitch () {}

		/** Apply switch function.
		 * Switches the elements in references according to current boolean
		 * value.  Swaps the elements if boolean is true, otherwise does nothing.
		 * It is templatized by the element type to be swapped.
		 * @return bool \c true if swapped, \c false otherwise
		 * @param F
		 * @param x reference to first element to be switched
		 * @param y reference to second element to be switched
		 */
		template <class Field>
		bool apply (const Field             &F,
			    typename Field::Element &x,
			    typename Field::Element &y) const;

		/** Apply switch transpose function.
		 * Switches the elements in references according to current boolean
		 * value.  Swaps the elements if boolean is true, otherwise does nothing.
		 * It is templatized by the element type to be swapped.
		 * @return bool \c true if swapped, \c false otherwise
		 * @param F
		 * @param x reference to first element to be switched
		 * @param y reference to second element to be switched
		 */
		template <class Field>
		bool applyTranspose (const Field             &F,
				     typename Field::Element &x,
				     typename Field::Element &y) const;

		template<typename _Tp1>
		struct rebind {
			typedef BooleanSwitch other;

		};

	protected:

		bool _s;

	}; // class boolean_switch

	/** Boolean switch factory
	 *
	 * This class facilitates construction of boolean switch objects by the
	 * butterfly matrix.
	 */
}// linbox
namespace LinBox {

	class BooleanSwitchFactory {
	public:
		/** Constructor from an STL vector of bools
		*/
		BooleanSwitchFactory (const std::vector<bool> &switches) :
		       	_switches (switches), _iter (switches.begin ())
		{}

		/** Construct and return a boolean switch object
		 *
		 * This function walks through the switches object given in the
		 * constructor, advancing on each invocation. It wraps around to the
		 * beginning of the vector when it reaches the end.
		 */
		BooleanSwitch makeSwitch ()
		{
			if (_iter == _switches.end ())
				_iter = _switches.begin ();

			return BooleanSwitch (*_iter++);
		}

	private:

		const std::vector<bool> &_switches;
		std::vector<bool>::const_iterator _iter;
	};

	template <class Field>
	inline bool BooleanSwitch::apply (const Field             &F,
					  typename Field::Element &x,
					  typename Field::Element &y) const
	{
		if (_s)
			std::swap (x, y);

		return _s;
	}

	template <class Field>
	inline bool BooleanSwitch::applyTranspose (const Field             &F,
						   typename Field::Element &x,
						   typename Field::Element &y) const
	{
		if (_s)
			std::swap (x, y);

		return _s;
	}

// End boolean switch
#endif
}// namespace LinBox

#endif // __LINBOX_butterfly_INL

// Local Variables:
// mode: C++
// tab-width: 4
// indent-tabs-mode: nil
// c-basic-offset: 4
// End:
// vim:sts=4:sw=4:ts=4:et:sr:cino=>s,f0,{0,g0,(0,\:0,t0,+0,=s
