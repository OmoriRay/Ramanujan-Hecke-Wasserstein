"""Finite certificates and numerical diagnostics. Run with Python 3.10+."""
import sys
from cmath import exp as cexp
from collections import Counter, deque
from decimal import Decimal, localcontext
from fractions import Fraction as F
from functools import cache, lru_cache
from math import acos, atan2, comb, cos, cosh, exp, gcd, hypot, isqrt, pi, sin, sqrt
from math import atanh, ceil, floor, prod, e, expm1, fsum, log, sinh, tan, tanh
from pathlib import Path


checks = 0


def require(test, message):
    global checks
    if not test:
        raise AssertionError(message)
    checks += 1


# Coefficients in increasing order. For exact computations x = 2 sqrt(q) t.
def mul(a, b):
    out = [0] * (len(a) + len(b) - 1)
    for i, u in enumerate(a):
        for j, v in enumerate(b):
            out[i+j] += u*v
    return out


def dot(a, b):
    return sum(x*y for x, y in zip(a, b))


def value(a, x):
    result = 0
    for c in reversed(a):
        result = result*x + c
    return result


def shifted(mu, poly):
    return [dot(poly, mu[i:]) for i in range(len(mu)-len(poly)+1)]


def solve(mu, rhs):
    # LDL elimination on a Hankel matrix. Positive pivots certify positivity.
    n = len(rhs)
    rows = [list(map(F, mu[i:i+n])) + [F(b)] for i, b in enumerate(rhs)]
    for i, row in enumerate(rows):
        require(row[i] > 0, "positive moment matrix")
        for lower in rows[i+1:]:
            ratio = lower[i]/row[i]
            for j in range(i+1, n+1):
                lower[j] -= ratio*row[j]
    result = [0]*n
    for i in reversed(range(n)):
        result[i] = (rows[i][-1]-dot(rows[i], result))/rows[i][i]
    return result


def moments(q, n):
    # Return counts on the infinite regular tree, by distance from root.
    layer = [1] + [0]*(n+1)
    mu = []
    for _ in range(n+1):
        mu.append(layer[0])
        layer = [layer[1], (q+1)*layer[0]+layer[2]] + [
            q*layer[i-1]+layer[i+1] for i in range(2, n+1)] + [0]
    return mu


def norm(q, j):
    return 1 + F(1, q) if j else F(1)


def polynomials(q, n):
    # q^(j/2) times U_j and X_j respectively.
    u, x = [], []
    for j in range(n+1):
        a = [0]*(j+1)
        for h in range(j//2+1):
            a[j-2*h] = (-q)**h * comb(j-h, h)
        u.append(a)
        b = a.copy()
        if j >= 2:
            for i, c in enumerate(u[j-2]):
                b[i] -= c
        x.append(b)
    return u, x


def check_basis():
    for q in (1, F(101, 100), 2, F(5, 2), 5, 13, 100):
        mu = moments(q, 48)
        u, x = polynomials(q, 24)
        for j, p in enumerate(x):
            require(dot(mu, u[j]) == int(j % 2 == 0), "U moment")
            require(dot(mu, mul(p, p)) == q**j*norm(q, j), "X norm")
            if j >= 2:
                rhs = [0]+x[j-1]
                for h, c in enumerate(x[j-2]):
                    rhs[h] -= (q+(j == 2))*c
                require(rhs == p, "X recurrence")
            for i in range(j):
                require(dot(mu, mul(x[i], p)) == 0, "orthogonal")
        for i in range(1, 13):
            for j in range(1, i+1):
                rhs = x[i+j].copy()
                for h in range(1, j+1):
                    factor = q-1 if h < j else q+(i == j)
                    for r, c in enumerate(x[i+j-2*h]):
                        rhs[r] += factor*q**(h-1)*c
                require(mul(x[i], x[j]) == rhs, "product")
    # At q=2 the nonzero raw nodes square to 5.
    for j in range(6):
        sample = F(4*(j == 0)+6*5**(j//2)*(j % 2 == 0), 10)
        require(sample == moments(2, 6)[j], "equal weights")


def moore(q, g):
    m = (g-1)//2
    if g % 2:
        return 1+(q+1)*sum(q**i for i in range(m))
    return 2*sum(q**i for i in range(m+1))


def rule(q, M, z, parity, mu, x):
    # Raw z. In the parity case work in s=x^2 and split each pair equally.
    m, odd = divmod(M, 2)
    if parity:
        n, extra = divmod(m, 2)
        target, left, degree, data = z*z, 0, m, mu[::2]
    else:
        n, extra = m, odd
        target, left, degree, data = z, -q-1, M, mu
    fixed = [-target, 1]
    if extra:
        fixed = mul(fixed, [-left, 1])
    modified = shifted(data, [-a for a in fixed])
    p = solve(modified, [-a for a in modified[n:2*n]]) + [1]
    # Multiplication compressed to degrees < n is self-adjoint and cyclic
    # (1 generates the monomials), with characteristic polynomial p.
    # These positive forms put all its simple roots strictly in the core.
    for bound in ([[0, 1], [4*q, -1]] if parity else [[4*q, 0, -1]]):
        solve(shifted(modified, bound), [0]*n)
    divisor = mul(fixed, p)
    # Lagrange integration in the quotient ring. The initial moments
    # determine the weights, then the node polynomial propagates them.
    size = len(divisor)-1
    got = data[:size]
    for j in range(size, degree+1):
        got.append(-dot(divisor[:-1], got[j-size:]))
    for j in range(M+1):
        actual = (0 if j % 2 else got[j//2]) if parity else got[j]
        require(actual == mu[j], "rule moment")
    # With two fixed nodes, localize by x-left to remove the left
    # atom. Vandermonde congruence proves all remaining weights positive.
    if extra:
        test = mul([target, -1], p)
        require(F(dot(test, data), value(test, left)) > 0, "left weight")
    solve(shifted(got, [-left, 1]) if extra else got, [0]*(n+1))
    lagrange = mul([-left, 1], p) if extra else p
    weight = F(dot(lagrange, data), value(lagrange, target))
    if odd and not parity:
        tilted = [F(a, z+q+1) for a in shifted(mu, [q+1, 1])]
        v = [z**j for j in range(m+1)]
        diag = dot(v, solve(tilted, v))
    else:
        indices = range(m % 2, m+1, 2) if parity else range(m+1)
        diag = sum(value(x[j], z)**2 / (q**j*norm(q, j)) for j in indices)
    require(weight > 0 and weight*diag == 1, "kernel mass")
    if z == q+1:
        endpoint = sum(q**i for i in range(m+1)) if parity else moore(q, M+1)
        require(weight*endpoint == 1, "Moore equality")


def check_rules():
    onesided_count = parity_count = 0
    for q in (1, 2, 4, 5, 9, 13, 16, 25):
        mu = moments(q, 24)
        _, x = polynomials(q, 10)
        low = F(isqrt(400*q-1)+1, 10)
        for z in sorted({low, (low+q+1)/2, F(q+1)}):
            require(4*q <= z*z <= (q+1)**2, "ambient node")
            for M in range(1, 19):
                for parity in (True, False):
                    rule(q, M, z, parity, mu, x)
                    if parity:
                        parity_count += 1
                    else:
                        onesided_count += 1
    require((onesided_count, parity_count) == (396, 396), "quadrature coverage")


@lru_cache(None)
def divisors(n):
    return [j for j in range(1, n + 1) if n % j == 0]


@lru_cache(None)
def mobius(n):
    if n == 1:
        return 1
    return -sum(mobius(d) for d in divisors(n) if d < n)


def phi(n):
    return sum(mobius(d) * (n // d) for d in divisors(n))


@lru_cache(None)
def psi(n):
    return sum(abs(mobius(d)) * (n // d) for d in divisors(n))


@lru_cache(None)
def h_weight(disc):
    # Positive argument = absolute value of a negative discriminant.
    count = 0
    for a in range(1, isqrt(disc // 3) + 1):
        for b in range(-a, a + 1):
            c, rem = divmod(b * b + disc, 4 * a)
            if rem or c < a or (b < 0 and (a == c or -b == a)):
                continue
            if gcd(a, b, c) == 1:
                count += 1
    return F(count, {3: 3, 4: 2}.get(disc, 1))


def gegenbauer(t, m, j):
    prev, cur = 0, 1
    for _ in range(j):
        prev, cur = cur, t * cur - m * prev
    return cur


def trace_character(conductor, x):
    if conductor == 1:
        return 1
    if conductor == 4:
        return (0, 1, 0, -1)[x % 4]
    if conductor == 7:
        return (0, 1, 1, -1, 1, -1, -1)[x % 7]
    if conductor == 5:
        return (0, 1, -1, -1, 1)[x % 5]
    return (0, 1, 0, -1, 0, -1, 0, 1)[x % 8]


@lru_cache(None)
def trace(k, level, m, conductor=1):
    require(conductor in (1, 4, 5, 7, 8) and level % conductor == 0, "test character")

    def chi(x):
        return trace_character(conductor, x)

    require(chi(-1) == (-1)**k, "weight parity")
    require(k >= 2 and gcd(m, level) == 1, "trace input")
    total = F(0)
    if isqrt(m) ** 2 == m:
        total += chi(isqrt(m)) * F((k - 1) * psi(level) * isqrt(m) ** (k - 2), 12)
    bound = isqrt(4 * m - 1)
    for t in range(-bound, bound + 1):
        disc = 4 * m - t * t
        h = F(0)
        for f in range(1, isqrt(disc) + 1):
            delta, rem = divmod(disc, f * f)
            if rem or delta % 4 not in (0, 3):
                continue
            g = gcd(f, level)
            roots = sum(chi(x) for x in elliptic(level, g, t, m))
            h += h_weight(delta) * roots * F(psi(level), psi(level // g))
        total -= gegenbauer(t, m, k - 2) * h / 2
    for a in divisors(m):
        b = m // a
        if a > b:
            continue
        total -= cusp(level, conductor, chi, a, b) * F(a ** (k - 1), 2 if a == b else 1)
    if k == 2 and conductor == 1:
        total += sum(divisors(m))
    require(total.denominator == 1, ("fractional trace", k, level, m, total))
    return total.numerator


def beta(n):
    return sum(mobius(j) * mobius(n // j) for j in divisors(n))


def new_trace(k, level, m, conductor=1):
    return sum(beta(level // d) * trace(k, d, m, conductor)
               for d in divisors(level) if d % conductor == 0)


def eta_product(powers, stop):
    require(sum(a * b for a, b in powers.items()) == 24, "leading term")
    coeff = [0, 1] + [0] * (stop - 1)
    for stride, power in powers.items():
        for j in range(stride, stop + 1, stride):
            for i in range(stop, j - 1, -1):
                coeff[i] += sum((-1)**r * comb(power, r) * coeff[i - r * j]
                                for r in range(1, min(power, i // j) + 1))
    return coeff


def check_hecke():
    require(h_weight(3) == F(1, 3) and h_weight(4) == F(1, 2), "unit weights")
    require(h_weight(23) == 3, "class number")
    forms = [(12, 1, {1: 24}), (2, 11, {1: 2, 11: 2}),
             (2, 14, {1: 1, 2: 1, 7: 1, 14: 1}),
             (2, 27, {3: 2, 9: 2}), (2, 32, {4: 2, 8: 2}), (2, 36, {6: 4})]
    euler_good_index_count = 0
    for k, level, powers in forms:
        coeff = eta_product(powers, 125)
        for m in range(1, 126):
            if gcd(m, level) != 1:
                continue
            expected = coeff[m]
            require(trace(k, level, m) == new_trace(k, level, m) == expected,
                    ("eta coefficient", k, level, m, expected, trace(k, level, m)))
            euler_good_index_count += 1
            if level == 11 and m % 2:
                require(trace(2, 22, m) == 2 * expected, ("old", m))
                require(new_trace(2, 22, m) == 0, ("new", m))
        for prime in (2, 3, 5):
            if level % prime == 0:
                continue
            for j in (2, 3):
                require(coeff[prime ** j] == gegenbauer(
                    coeff[prime], prime ** (k - 1), j), ("recurrence", level))
    require(euler_good_index_count == 482, "eta coverage")
    for m in range(1, 42):
        require(trace(2, 1, m) == 0, ("empty", m))
    require([trace(12, 1, m) for m in (2, 3, 4, 8, 9)] ==
            [-24, 252, -1472, 84480, -113643], "tau")
    for k in (2, 4, 6, 12):
        for m in range(1, 32, 2):
            require(new_trace(k, 16, m, 8) == 0, ("empty character", k, m))
        for level in (5, 10, 25, 50):
            require(new_trace(k, level, 1, 5) >= 0, ("dimension", k, level))


def elliptic(N, g, t, m):
    return [x for x in range(N) if gcd(x, N) == 1 and (x*x-t*x+m) % (N*g) == 0]


def cusp(N, conductor, chi, a, b):
    total = 0
    for c in divisors(N):
        g = gcd(c, N//c)
        if (b-a) % g == 0 and (N//conductor) % g == 0:
            y = next(x for x in range(N) if (x-a) % c == (x-b) % (N//c) == 0)
            total += chi(y)*phi(g)
    return total


def check_sheets():
    histograms = sums = 0
    for N in (1, 2, 4, 6, 8, 9, 12, 16, 25, 27, 35, 49):
        units = [j for j in range(N) if gcd(j, N) == 1]
        columns = [(u, v) for u in range(N) for v in range(N) if gcd(u, v, N) == 1]
        lines = {min((u*j % N, v*j % N) for j in units) for u, v in columns}
        require(len(lines) == psi(N), "projective lines")
        for a in range(-2, 3):
            for b in range(-5, 0):
                for c in range(1, 6):
                    for d in range(-2, 3):
                        m, t = a*d-b*c, a+d
                        if t*t >= 4*m or gcd(m, N) != 1:
                            continue
                        g = gcd(b, c, d-a, N)
                        actual = Counter(j for u, v in lines for j in units
                                         if ((a-j)*u+b*v) % N == ((d-j)*v+c*u) % N == 0)
                        expected = {j: psi(N)//psi(N//g) for j in elliptic(N, g, t, m)}
                        require(actual == expected, "elliptic lines")
                        histograms += 1
        if N not in (8, 9, 12, 16, 25, 27, 35, 49):
            continue
        for C in (1, 7, 8, 9, 12, 25, 49):
            if N % C:
                continue
            if C == 1:
                phases, order = {0: 0}, 1
            elif C in (8, 12):
                phases, order = {1: 0, C-1: 0, C//2-1: 1, C//2+1: 1}, 2
            else:
                h = phi(C)
                r = next(i for i in range(C) if len({pow(i, j, C) for j in range(h)}) == h
                         and gcd(i, C) == 1)
                order = h//2
                phases = {pow(r, j, C): j % order for j in range(h)}

            for a, d in ((1, 1), (1, 2), (1, 4), (2, 2), (2, 5), (1, 8), (3, 3)):
                if gcd(a*d, N) != 1:
                    continue
                total = Counter()
                histogram = Counter()
                for u, v in columns:
                    x, y = next((x, y) for x in range(N) for y in range(N)
                                if (u*y-v*x-1) % N == 0)
                    for b in range(int(a == d), d*N):
                        if v*((a-d)*y-v*b) % N == 0:
                            phase = phases[(a+v*x*(a-d)-u*v*b) % C]
                            total[phase] += 1
                            if a == d:
                                histogram[b, phase] += 1
                # Pair opposite phases of the branch parameter before
                # applying the half weight, including self-opposite classes.
                require(all(h == histogram[d*N-b, j] for (b, j), h in histogram.items()), "pairing")
                if a == d:
                    total[phases[a % C]] += len(columns)
                # Both sides have the same factor 1/2 for equal divisors.
                # Compare phase sums exactly in Z[x]/Phi_order.
                coeff = []
                for j in range(order):
                    def indicator(y):
                        return int(phases[y % C] == j)
                    expected = d*cusp(N, C, indicator, a, d)*len(columns)*N
                    coeff.append(total[j]*psi(N)-expected)
                cyclo = cyclotomic(order)
                while len(coeff) >= len(cyclo):
                    top = coeff[-1]
                    for j, c in enumerate(reversed(cyclo)):
                        coeff[-1-j] -= top*c
                    coeff.pop()
                require(not any(coeff), "cusp sheets")
                sums += 1
    require((histograms, sums) == (4058, 79), ("sheet coverage", histograms, sums))


@lru_cache(None)
def cyclotomic(n):
    # Ascending coefficients of (x^n-1) divided by all proper factors.
    poly = [-1]+[0]*(n-1)+[1]
    for d in divisors(n)[:-1]:
        factor = cyclotomic(d)
        quotient = []
        while len(poly) >= len(factor):
            top = poly[-1]
            quotient.append(top)
            for j, c in enumerate(reversed(factor)):
                poly[-1-j] -= top*c
            poly.pop()
        require(not any(poly), "cyclotomic division")
        poly = quotient[::-1]
    return poly


def check_bounds():
    for r in (2, 3, 5, 7, 11, 13, 17):
        for e in range(1, 11):
            for c in range(e+1):
                if (r, c) == (2, 1):
                    continue
                local = sum(beta(r**j)*(1 if e == j else (r+1)*r**(e-j-1))
                            for j in range(min(2, e-c)+1))
                if r == 2 and e == c+1 and c >= 2:
                    require(local == 0, "empty local factor")
                else:
                    require(local*(e+1)**2 >= r**e, "local lower bound")
    C = 5*8*4*2//2+2
    require(C == 162 and 4*C == 648, "constants")
    for N, conductor in ((1, 1), (11, 1), (22, 1), (27, 1), (36, 1),
                         (5, 5), (25, 5), (50, 5), (16, 8), (32, 8)):
        for k in (2, 4, 12):
            for op in (trace, new_trace):
                dim = op(k, N, 1, conductor)
                main = psi(N) if op == trace else sum(
                    beta(N//d)*psi(d) for d in divisors(N) if d % conductor == 0)
                require(dim >= 0, "nonnegative dimension")
                for r in (2, 3, 5):
                    if N % r == 0:
                        continue
                    sign = trace_character(conductor, r)
                    seq, residuals, scales = [], [], []
                    for j in range(5):
                        m = r**j
                        tr = op(k, N, m, conductor)
                        seq.append(tr)
                        scalar = 0 if j % 2 else F((k-1)*main*sign**(j//2)*m**(k//2-1), 12)
                        scale = m**(k-1)*m**6*N*len(divisors(N))**6
                        require((tr-scalar)**2 <= C*C*scale, "trace estimate")
                        residual = tr if j < 2 else tr-sign*r**(k-2)*seq[j-2]
                        residuals.append(residual)
                        scales.append(scale)
                    if dim:
                        # Cancel the common odd-index square root in both vectors.
                        def normalized(values):
                            return [F(t, dim*(sign*r**(k-1))**(j//2))
                                    for j, t in enumerate(values)]
                        u = normalized(seq)
                        expected = [1, u[1]]+[u[j]-u[j-2]/r for j in range(2, len(u))]
                        require(normalized(residuals) == expected, "X moments")
                        for residual, scale in zip(residuals[1:], scales[1:]):
                            require(residual**2 <= 648**2*scale, "X estimate")


def check_adjoint():
    # Even quartic character modulo 17. Gaussian integers here lie well
    # within the exact range of binary64. Reverse each weighted edge.
    chi = {pow(3, j, 17): 1j**j for j in range(16)}
    for m in (3, 6, 9, 15):
        forward = [[0j]*4 for _ in range(4)]
        reverse = [[0j]*4 for _ in range(4)]
        for a in divisors(m):
            d = m//a
            require(chi[a].conjugate() == chi[m].conjugate()*chi[d], "adjugate")
            i, j = a % 4, d % 4
            forward[i][j] += m*chi[a]
            reverse[j][i] += m*chi[a].conjugate()
        for i in range(4):
            for j in range(4):
                entry = sum(m*chi[a] for a in range(1, m+1)
                            if m % a == 0 and (a % 4, (m//a) % 4) == (i, j))
                require(forward[i][j] == entry, "forward matrix")
                require(reverse[j][i] == entry.conjugate(), "reverse matrix")
                require(reverse[j][i] == chi[m].conjugate()*forward[j][i], "adjoint")
    for e in range(1, 14):
        for f in range(1, 14):
            order = f-e
            require(order > -e and order+e-1 == f-1, "cusp order")
            candidates = [j for j in range(order, order+e*f, f) if j % e == 0]
            require(len(candidates) == gcd(e, f) > 0, "sheet candidates")
            for h in range(1, e+1):
                j = h*f-e
                total = sum(cexp(2j*pi*((s*j) % e)/e) for s in range(e))
                require(abs(total-(e if j in candidates else 0)) < 1e-12
                        and (j >= 0 or j not in candidates), "sheet projection")


def lps_5_13():
    # Projective classes of products of the six norm-5 generators.
    def multiply(x, y):
        a, b, c, d = x
        e, f, g, h = y
        z = (a*e+b*g, a*f+b*h, c*e+d*g, c*f+d*h)
        scale = pow(next(t for t in z if t % 13), -1, 13)
        return tuple(t * scale % 13 for t in z)
    generators = []
    for a, b, c in ((2, 0, 0), (0, 2, 0), (0, 0, 2)):
        for i in (5, -5):
            # The signs act on the full imaginary quaternion.
            sign = i // 5
            generators.append((1 + i*a, sign*b + i*c, -sign*b + i*c, 1 - i*a))
    require(all((a*d-b*c) % 13 == 5 for a,b,c,d in generators), "LPS determinant")
    vertices = [(1, 0, 0, 1)]
    labels = {vertices[0]: 0}
    graph = []
    for x in vertices:
        row = set()
        for y in generators:
            v = multiply(x, y)
            if v not in labels:
                labels[v] = len(vertices)
                vertices.append(v)
            row.add(labels[v])
        graph.append(row)
    require(len(graph) == 2184, "PGL size")
    return graph


def check_simple(graph):
    for i, row in enumerate(graph):
        require(len(row) == len(graph[0]) and i not in row, "simple regular")
        require(all(i in graph[j] for j in row), "undirected")


def girth(graph, transitive):
    best = len(graph) + 1
    for root in range(1 if transitive else len(graph)):
        dist, parent = {root: 0}, {root: None}
        queue = deque([root])
        while queue:
            i = queue.popleft()
            for j in graph[i]:
                if j not in dist:
                    parent[j] = i
                    dist[j] = dist[i] + 1
                    queue.append(j)
                elif parent[i] != j:
                    best = min(best, dist[i] + dist[j] + 1)
    return best


def return_counts(graph, root, m):
    # Directed edge DP independent of the adjacency polynomial recursion.
    dp = Counter((root, j) for j in graph[root])
    result = [1]
    q = len(graph[0])-1
    powers = [[int(i == root) for i in range(len(graph))]]
    for j in range(1, m+1):
        prev = powers[-1]
        powers.append([sum(prev[i] for i in row) for row in graph])
        # Evaluate q^(j/2) U_j - q^((j-2)/2) U_(j-2) by monomial expansion.
        polynomial = [0] * len(graph)
        for degree, sign in ((j, 1), (j-2, -1)):
            for h in range(degree//2+1):
                factor = sign * (-q)**h * comb(degree-h, h)
                for i, value in enumerate(powers[degree-2*h]):
                    polynomial[i] += factor * value
        endpoints = [0] * len(graph)
        for (_, v), count in dp.items():
            endpoints[v] += count
        require(endpoints == polynomial, ("integer walk identity", root, j))
        result.append(endpoints[root])
        if j == m:
            break
        nxt = Counter()
        for (v, w), n in dp.items():
            for j in graph[w]:
                if j != v:
                    nxt[w, j] += n
        dp = nxt
    return result


def apply_graph(graph, v):
    return [sum(v[j] for j in row) for row in graph]


def lps_quantiles(poly, mu):
    # Isolate all distinct squared eigenvalues, then recover multiplicities
    # by integrating the Lagrange polynomials against the projected traces.
    with localcontext() as ctx:
        ctx.prec = 80
        p = [Decimal(c.numerator)/c.denominator for c in poly]
        require(p[0] == 0, "zero eigenvalue")
        roots = [Decimal(0)]
        lo = Decimal(0)
        for i in range(1, 10001):
            hi = Decimal(i)/500
            if value(p[1:], lo) and value(p[1:], lo)*value(p[1:], hi) <= 0:
                a, b = lo, hi
                for _ in range(200):
                    mid = (a+b)/2
                    if value(p[1:], a)*value(p[1:], mid) <= 0:
                        b = mid
                    else:
                        a = mid
                roots.append((a+b)/2)
            lo = hi
        require(len(roots) == len(p)-1, "LPS roots")
        spectrum = []
        for x in roots:
            quotient = [Decimal(1)]
            for c in p[-2:0:-1]:
                quotient.append(c+x*quotient[-1])
            quotient.reverse()
            mass = dot(quotient, mu)/value(quotient, x)
            count = round(mass)
            require(count > 0 and abs(mass-count) < Decimal("1e-25"), "multiplicity")
            if x:
                require(count % 2 == 0, "paired multiplicity")
                spectrum.extend([sqrt(x), -sqrt(x)]*(count//2))
            else:
                spectrum.extend([0.]*count)
    require(len(spectrum) == 2182 and round(max(spectrum), 6) == 4.249721, "LPS spectrum")
    for values, expected in ((spectrum+[6, -6], (.347165, .038228)),
                             (spectrum, (.081589, .038395))):
        require(tuple(round(x, 6) for x in empirical(5, values)) == expected, "LPS transport")


def empirical(q, values, finite=False):
    n = len(values)
    left, sup, discrepancy = 1., 0., 0.
    full = [0.]*4
    core = [0.]*4
    tail = [0.]*4
    for i, x in enumerate(sorted(values, reverse=True)):
        t = x/(2*sqrt(q))
        clipped = min(1., max(-1., t))
        rank = cdf(q, acos(clipped))
        discrepancy = max(discrepancy, rank-i/n, (i+1)/n-rank)
        right = cos(angle(q, (i+1)/n))
        sup = max(sup, abs(t-left), abs(t-right))
        left = right
        if finite:
            for j in range(80):
                target = cos(angle(q, (80*i+j+.5)/(80*n)))
                for h, order in enumerate((1, 1.5, 2, 3)):
                    full[h] += abs(t-target)**order/(80*n)
                    core[h] += abs(clipped-target)**order/(80*n)
                    tail[h] += abs(t-clipped)**order/(80*n)
    if finite:
        for h, order in enumerate((1, 1.5, 2, 3)):
            a, b, c = (v[h]**(1/order) for v in (full, core, tail))
            require(max(b, c) <= a+1e-12 and a <= b+c+1e-12, "clamp bounds")
            if order == 1:
                require(abs(a-b-c) < 1e-12, "additive W1")
    return sup, discrepancy


def check_spectrum(graph, bip):
    # For a vertex-transitive graph, rooted moments times n are traces.
    # Remove the simple trivial eigenvalues. Zero squared norm of a
    # monic polynomial proves that the residual support has been exhausted.
    n, d = len(graph), len(graph[0])
    v = [1]+[0]*(n-1)
    mu = []
    for j in range(161):
        power = j*(1+bip)
        mu.append(n*v[0]-d**power*(1+bip))
        if j and j % 2 == 0:
            h = j//2
            poly = solve(mu, [-a for a in mu[h:j]])+[1]
            if dot(mul(poly, poly), mu) == 0:
                # On the complete support, positivity is equivalent to
                # strict positivity of 4q-x^2 at every nontrivial atom.
                bound = [4*(d-1), -1] if bip else [4*(d-1), 0, -1]
                solve(shifted(mu, bound), [0]*h)
                if n == 2184:
                    lps_quantiles(poly, mu)
                return
        v = apply_graph(graph, v)
        if bip:
            v = apply_graph(graph, v)
    raise AssertionError("spectral rank")


def switched(graph):
    n = len(graph)
    result = [row.copy() for row in graph]+[{i+n for i in row} for row in graph]
    v = min(graph[0])
    for i in (0, n):
        result[i].remove(i+v)
        result[i+v].remove(i)
        result[i].add(n-i+v)
        result[n-i+v].add(i)
    return result


def check_switch():
    graph = switched([set(range(4))-{i} for i in range(4)])
    check_simple(graph)
    require(girth(graph, False) == 3, "switch girth")
    # Newton identities from traces of powers of the actual adjacency.
    powers = [[int(i == j) for i in range(8)] for j in range(8)]
    traces, coeff = [], [1]
    for k in range(1, 9):
        powers = [apply_graph(graph, row) for row in powers]
        traces.append(sum(row[i] for i, row in enumerate(powers)))
        coeff.append(-F(dot(coeff, traces[::-1]), k))
    expected = mul(mul([-3, 1], [-5, 0, 1]), [-1, 1])
    for _ in range(4):
        expected = mul(expected, [1, 1])
    require(coeff[::-1] == expected and 5 < 4*2, "K4 spectrum")


def check_graph(graph, n, d, g, returns, bip, transitive=True):
    check_simple(graph)
    require((len(graph), len(graph[0]), girth(graph, transitive)) == (n, d, g), "graph data")
    color = {0: 0}
    queue = deque([0])
    while queue:
        i = queue.popleft()
        for j in graph[i]:
            if j not in color:
                color[j] = 1-color[i]
                queue.append(j)
    require(len(color) == n, "connected")
    require(all(color[i] != color[j] for i in color for j in graph[i]) == bip, "bipartite")
    roots = [0] if transitive else range(n)
    counts = [return_counts(graph, i, g) for i in roots]
    require(all(not any(row[1:g]) for row in counts), "short walks")
    require(sum(row[g] for row in counts)*n == returns*len(roots), "closed walks")
    bound = moore(d-1, g)
    require(n >= bound and (n == bound) == (n in (10, 62)), "Moore graph")
    if not transitive:
        v = [1]*(n//2)+[-1]*(n//2)
        rayleigh = F(dot(v, apply_graph(graph, v)), n)
        require(rayleigh == d-F(8, n) and rayleigh**2 > 4*(d-1), "switch outlier")
        # Two positive nontrivial eigenvalues exceed sqrt(5), approximately
        # 3.05447929 and 5.95492550. The symmetric update has absolute row
        # sums at most 2, so Weyl gives lambda_3 <= sqrt(5)+2 < 5.
        # The interval below lies in (5, 6), isolating lambda_2 since
        # lambda_1 = 6. Bipartiteness gives the negative counterpart.
        for _ in range(64):
            v = [d*a+b for a, b in zip(v, apply_graph(graph, v))]
        w = apply_graph(graph, v)
        lam = F(dot(v, w), dot(v, v))
        residual = [b-lam*a for a, b in zip(v, w)]
        error2 = dot(residual, residual)/dot(v, v)
        require(error2 >= 0 and dot(v, residual) == 0, "switch residual")
        margin = F(1, 2000000)-abs(lam-F(5954926, 1000000))
        require(margin > 0 and error2 < margin**2, "switch eigenvalue")
        return
    check_spectrum(graph, bip)
    trivial = 1+int(bip)
    tau0 = F(trivial, n)
    for deleted in range(trivial+1):
        tau = F(deleted, n)
        mass = (tau0-tau)/(1-tau)
        # Compare p-th powers in units of the positive gap R-1.
        actual = F(trivial-deleted, n-deleted)
        require(mass == actual, "retained mass")
        gap = d/(2*sqrt(d-1))-1
        for p in (1, 2, 3, 12, float("inf")):
            tail = gap*float(mass)**(1/p) if mass else 0
            require((tail > 0) == (deleted < trivial), "tail support")
            if p == float("inf"):
                require(tail == gap*bool(actual), "infinite tail")
            else:
                require(abs((tail/gap)**p-float(actual)) < 1e-14, "finite tail")



def check_graphs():
    petersen = [set() for _ in range(10)]
    for i in range(5):
        for u, v in ((i, (i+1)%5), (i, i+5), (i+5, 5+(i+2)%5)):
            petersen[u].add(v)
            petersen[v].add(u)
    empirical(2, [3]+[1]*5+[-2]*4, finite=True)
    check_graph(petersen, 10, 3, 5, 120, False)
    # Incidence graph of points and lines over F_5.
    pts = [(1, i, j) for i in range(5) for j in range(5)]
    pts += [(0, 1, j) for j in range(5)] + [(0, 0, 1)]
    n = len(pts)
    graph = [set() for _ in range(2*n)]
    for i, x in enumerate(pts):
        for j, y in enumerate(pts):
            if sum(a*b for a, b in zip(x, y)) % 5 == 0:
                graph[i].add(n+j)
                graph[n+j].add(i)
    check_graph(graph, 62, 6, 6, 46500, True)
    check_graph(switched(graph), 124, 6, 6, 90000, True, False)
    check_graph(lps_5_13(), 2184, 6, 8, 1048320, True)


def density(q, v):
    if q == 1:
        return 1/pi
    b = 1/q
    return 2*(1+b)/pi*sin(v)**2/((1-b)**2+4*b*sin(v)**2)


def cdf(q, v):
    if v == 0 or v == pi or v == pi/2 or q == 1:
        return v/pi
    if v > pi/2:
        return 1-cdf(q, pi-v)
    b = 1/q
    # Integrate the density through degree seven near the lower endpoint.
    if v < .001*(1-b):
        t = v*v
        a = 4*b/(1-b)**2
        return (2*(1+b)*v*t/(pi*(1-b)**2)
                * (1/3-t*(1/3+a)/5+t*t*(2/45+2*a/3+a*a)/7))
    if b < .05:
        series = sum(b**(j-1)*sin(2*j*v)/(2*j) for j in range(1, 16))
        return v/pi-(1-b)*series/pi
    arg = atan2((1+b)*sin(v), (1-b)*cos(v))
    return ((1+b)*v-(1-b)*arg)/(2*pi*b)


def angle(q, rank):
    if rank == 0 or rank == 1:
        return rank*pi
    lo, hi = 0., pi
    for _ in range(54):
        mid = (lo+hi)/2
        if cdf(q, mid) < rank:
            lo = mid
        else:
            hi = mid
    return (lo+hi)/2


def mode(q, n, v):
    if not n:
        return 1
    return (1+1/q)*cos(n*v)+(1-1/q)*cos(v)*sin(n*v)/sin(v)


def check_angles():
    require(density(1, 0) == density(1, pi) == 1/pi, "arcsine density")
    tiny = 3.5e-10
    leading = 5*tiny**3/(4*pi)
    require(abs(cdf(5, tiny)/leading-1) < 1e-14, "endpoint CDF")
    for q in (2, 5, 21):
        # Composite Simpson integration independent of the CDF branches.
        step = pi/4096
        integral = step/3*sum(density(q, i*step)*(1 if i in (0, 1024) else 2+2*(i % 2))
                              for i in range(1025))
        require(abs(cdf(q, pi/4)-integral) < 1e-12
                and abs(cdf(q, 3*pi/4)-(1-integral)) < 1e-12, "interior CDF")
    for q in (1, 1.01, 2, 5, 21, 10**18):
        require(angle(q, 0) == cdf(q, 0) == 0 and angle(q, 1) == pi
                and cdf(q, pi) == 1, "endpoints")
        for i in range(1, 32):
            v = pi*i/32
            require(abs(angle(q, cdf(q, v))-v) < 1e-12, "inverse")
            if q == 10**18:
                require(abs(cdf(q, v)-(v-sin(2*v)/2)/pi) < 3e-16, "large q")
            prev, cur = 1, 2*cos(v)
            for j in range(1, 21):
                require(abs(mode(q, j, v)-cur) < 2e-12, "angular X")
                prev, cur = cur, 2*cos(v)*cur-(1+(j == 1)/q)*prev


def check_reflection():
    for q in (1, 2, 5, 13):
        mu = moments(q, 56)
        _, x = polynomials(q, 28)
        # At the ambient endpoint all scaled coefficients are rational.
        z = q+1
        for k in (0, 2, 6, 10):
            poly = [F(0)]*29
            if k == 0:
                poly[0] = 1
            else:
                for i in range(0, k+1, 2):
                    factor = F(value(x[i], z), q**(i//2))/norm(q, i)
                    for h, sign in ((i, 1), (2*k+2-i, -1)):
                        for r, c in enumerate(x[h]):
                            poly[r] += sign*factor*c/q**(h//2)
            require(k or (poly[0] == 1 and not any(poly[1:])), "constant branch")
            # Linear budget w_j=j. Choose eta between adjacent thresholds.
            rho = {j: 1-exp(-1/j)/sqrt(q) for j in range(2, 29, 2)}
            D = {j: 1+(1-1/q)/rho[j] for j in rho}
            threshold = {j: rho[j]/(j*D[j]) for j in rho}
            eta = (threshold.get(k, 2*threshold[2])+threshold[k+2])/2
            H = min(1, min((rho[j]/D[j]**2+eta*j/D[j])/q**(j//2) for j in rho))
            eps = .01*H
            require(eps > 0 and abs(100*eps-H) <= 1e-15*H, "reflection mass")
            weighted = shifted(mu, poly)
            require(dot(poly, weighted) > 0, "nonzero correction")
            for j in range(29):
                correction = dot(weighted, x[j])
                atom = value(x[j], z) if j % 2 == 0 else 0
                if j <= k or j % 2:
                    require(correction == atom, "matched reflection")
                else:
                    i = 2*k+2-j
                    expected = (-value(x[i], z)*q**((j-i)//2)*norm(q, j)/norm(q, i)
                                if k and i >= 0 else 0)
                    require(correction == expected, "reflected coefficient")
                    require(eps*abs(atom-correction)/q**(j//2) <= eta*j, "moment budget")
            for i in range(101):
                require(1-eps*value(poly, 2*sqrt(q)*cos(i*pi/100)) >= .5, "core margin")


def check_cutoff():
    # sin^2(v) cos(Lv) has precisely the three displayed frequencies.
    for M in (3, 5, 16, 33, 64):
        L = M+3
        terms = {L: F(1, 2), L-2: F(-1, 4), L+2: F(-1, 4)}
        require(min(terms) > M, "cutoff frequencies")
        N = 1024
        shifts, angular, raw = [], 0., 0.
        moments = [0.]*(M+1)
        for i in range(N):
            v = (i+.5)*pi/N
            change = .02*sin(v)**2*cos(L*v)
            require(density(2, v) > 2*abs(change), "both signs positive")
            for j in range(M+1):
                moments[j] += change*mode(2, j, v)*pi/N
            primitive = .02*sum(float(c)*sin(h*v)/h for h, c in terms.items())
            shifts.append(2*abs(primitive))
            angular += shifts[-1]*pi/N
            raw += shifts[-1]*sin(v)*pi/N
        require(max(map(abs, moments)) < 1e-13, "same moments")
        require(M*min(max(shifts), angular, raw) > .003, "opposite signs separated")


def check_edge():
    q = 5
    kap = 1-1/q
    for exponent in (12, 18):
        eta = 2.**-exponent
        low, high = sqrt(eta*kap), kap/4
        rate = .02*eta/kap
        mass = rate*(high-low)
        pieces = [(low, high, rate), (1., 1.5, -2*mass)]
        accumulated = 0.
        samples = []
        for a, b, change in pieces:
            step = (b-a)/512
            for i in range(512):
                v = a+(i+.5)*step
                require(density(q, v)+change > 0, "edge positivity")
                samples.append((v, step*change))
            accumulated += (b-a)*change
        require(abs(accumulated) < eta*1e-14, "compensated mass")
        for n in range(1, 65):
            require(abs(sum(w*mode(q, n, v) for v, w in samples)) < eta, "edge modes")

        def shift(v):
            return sum(max(0, min(b, v)-a)*change for a, b, change in pieces)

        require(abs(shift(1.25)-mass/2) < eta*1e-14 and shift(1.5) == 0, "middle CDF")
        shells = []
        left = 2*low
        while 2*left <= high:
            cost = 0.
            for i in range(32):
                v = left*(1+(i+.5)/32)
                target = angle(q, cdf(q, v)+shift(v))
                cost += left/32*(density(q, v)+rate)*abs(v-target)**3
            shells.append(cost/eta**3)
            left *= 2
        require(len(shells) >= 2 and 0 < max(shells) < 20*min(shells), "uniform log")


def check_linear():
    q = 5
    for exponent in (12, 18):
        eta = 2.**-exponent
        modes = sorted({int(2**(j/2)) for j in range(4*exponent//3+1)})
        errors = [0.]*len(modes)
        start = 1.
        angular, raw = [], []
        for j in range(exponent//2, 2*exponent//3+1):
            step = 2.**-j
            count = 2**(4*j-2*exponent)
            signs = other = [1]
            while len(signs) < count:
                signs, other = signs+other, signs+[-a for a in other]
            ca = ct = 0.
            for i, sign in enumerate(signs):
                for h in range(8):
                    u = (h+.5)/8
                    v = start+step*(i+u)
                    change = .02*sign*cos(2*pi*u)
                    rank = cdf(q, v)+.02*step*sign*sin(2*pi*u)/(2*pi)
                    target = angle(q, rank)
                    weight = step/8*(density(q, v)+change)
                    require(weight > 0, "linear positivity")
                    ca += weight*abs(v-target)**3
                    ct += weight*abs(cos(v)-cos(target))**3
                    for r, n in enumerate(modes):
                        errors[r] += step/8*change*mode(q, n, v)
            start += count*step
            angular.append(ca/eta**2)
            raw.append(ct/eta**2)
        for costs in (angular, raw):
            require(0 < max(costs) < 15*min(costs), "linear log")
        require(all(abs(e) < eta*(n+1) for n, e in zip(modes, errors)), "linear modes")


def check_scales():
    for exponent in (12, 18):
        delta = 2.**-exponent
        for p, coordinate in ((1.5, lambda v: v), (3, cos)):
            blocks = []
            for j in range(2, exponent):
                u = 2.**-j
                cost = 0.
                for i in range(16):
                    rank = u*(1+(i+.5)/16)
                    a, b = angle(5, rank), angle(5, rank-delta)
                    cost += u/16*abs(coordinate(a)-coordinate(b))**p
                blocks.append(cost/delta**p)
            require(0 < max(blocks) < 12*min(blocks), "discrepancy log")
    # Compare the exact parity mass times gap^p to the core scale.
    for M in (256, 1024, 4096):
        ratios = []
        for p in (sqrt(M)/2, sqrt(M), 5*sqrt(M)):
            u = 2*p/M
            z = cosh(u)
            prev, cur = 1., 2*z
            diag = 1.
            for j in range(1, M//2+1):
                if j % 2 == 0:
                    diag = hypot(diag, cur/sqrt(1.2))
                prev, cur = cur, 2*z*cur-(1+.2*(j == 1))*prev
            ratios.append(M*(z-1)*diag**(-2/p))
        require(ratios[0] < .1 and .02 < ratios[1] < .4 and ratios[2] > 1, "crossover")



def basis(x, b, m):
    vals = [type(x)(1)]
    if m:
        vals.append(2*x)
    for j in range(2, m+1):
        vals.append(2*x*vals[-1] - (1+b if j == 2 else 1)*vals[-2])
    return vals


def kernel_coeffs(z, b, m):
    return [v / (1+b if i else 1) if (m-i) % 2 == 0 else Decimal(0)
            for i, v in enumerate(basis(z, b, m))]


def slope(z, b, m):
    # Derivative of log B from the diagonal sum.
    vals = basis(z, b, m)
    deriv = [Decimal(0), Decimal(2)]
    for j in range(2, m+1):
        deriv.append(2*vals[j-1]+2*z*deriv[-1]-deriv[-2])
    a = kernel_coeffs(z, b, m)
    return 2*dot(a, deriv)/dot(a, vals)


def bisect_root(fun, lo, hi):
    sign = fun(lo) > 0
    for _ in range(212):
        mid = (lo+hi)/2
        value = fun(mid)
        if not value or mid == lo or mid == hi:
            return mid
        if (value > 0) == sign:
            lo = mid
        else:
            hi = mid
    return (lo+hi)/2


def solve_weights(xs, b):
    # Interpolate in even X_i on nonnegative nodes (combined pair masses).
    n = len(xs)
    rows = list(zip(*(basis(x, b, 2*n-2)[::2] for x in xs)))
    a = [list(row)+[Decimal(i == 0)] for i, row in enumerate(rows)]
    for i in range(n):
        k = max(range(i, n), key=lambda j: abs(a[j][i]))
        a[i], a[k] = a[k], a[i]
        a[i] = [v/a[i][i] for v in a[i]]
        for j in range(n):
            if j != i:
                a[j] = [x-a[j][i]*y for x, y in zip(a[j], a[i])]
    return [row[-1] for row in a]


def tail(q, M, p):
    m, b = M//2, 1/q
    R = (q+1)/(2*q.sqrt())

    def station(x):
        return (x-1)*slope(x, b, m)-p

    z = R if station(R) <= 0 else bisect_root(station, Decimal(1), R)
    require(station(z) < Decimal("1e-55") and
            (z == R or abs(station(z)) < Decimal("1e-55")), "tail optimizer")
    coeff = kernel_coeffs(z, b, m)

    def kernel(x):
        return dot(coeff, basis(x, b, m))

    B = kernel(z)
    boundary = dot(kernel_coeffs(R, b, m), basis(R, b, m))
    require(abs(boundary-sum(q**i for i in range(m+1))) < Decimal("1e-58"), "boundary kernel")
    xs, w = tail_rule(z, b, M, kernel, B)
    return tail_bounds(z, R, p, b, coeff, kernel, B, xs, w)


def tail_rule(z, b, M, kernel, B):
    m = M//2
    roots = [Decimal(0)] if m % 2 else []
    left = Decimal("1e-15")
    for i in range(1, 129):
        right = Decimal(i)/128
        if kernel(left)*kernel(right) < 0:
            roots.append(bisect_root(kernel, left, right))
        elif not kernel(right):
            roots.append(right)
        left = right
    require(len(roots) == (m+1)//2 and all(0 <= x < 1 for x in roots), "tail roots")
    require(all(abs(kernel(x)) < Decimal("1e-54") for x in roots), "kernel zeros")
    xs = roots+[z]
    w = solve_weights(xs, b)
    require(min(w) > 0 and abs(w[-1]*B-1) < Decimal("1e-52"), "pair masses")
    signed = [(s*x, a/2) for x, a in zip(xs, w) if x for s in (-1, 1)]
    if m % 2:
        signed.append((Decimal(0), w[0]))
    require(len(signed) == m+2, "signed size")
    for j, col in enumerate(zip(*(basis(x, b, M) for x, _ in signed))):
        require(abs(dot(col, [a for _, a in signed])-int(j == 0)) < Decimal("1e-51"), "signed moments")
    deriv = sum((1/(z-x) for x, _ in signed if abs(x) < 1), Decimal(0))
    require(abs(2*deriv-slope(z, b, m)) < Decimal("1e-52"), "log derivative")
    return xs, w


def tail_bounds(z, R, p, b, coeff, kernel, B, xs, w):
    # Scaled by (R-1)^p so even near q=1 the LP has a useful objective.
    scale = R-1 if R > 1 else Decimal(1)
    top = ((z-1)/scale)**p
    target = top/B

    # Primal and dual certificates for the finite LP on the augmented grid.
    # The signed rule is feasible. Integrate the dual square by orthogonality.
    primal = sum(a*((x-1)/scale)**p for x, a in zip(xs, w) if x >= 1)
    dual = top*sum(c*c*(1+b if i else 1) for i, c in enumerate(coeff))/B**2
    tol = Decimal("1e-50")
    require(abs(primal-target) < tol and abs(dual-target) < tol, "tail equality")
    grid = xs + [R*i/300 for i in range(301)] + [1+(R-1)*i/100 for i in range(101)]
    require(all(top*(kernel(x)/B)**2 + tol >= (max(x-1, 0)/scale)**p
                for x in grid), "dual majorant")
    return z < R


def check_tail():
    with localcontext() as ctx:
        ctx.prec = 76
        cases = [tail(Decimal(q), M, Decimal(p))
                 for q in ("1", "1.01", "2", "5", "13", "100")
                 for M in (1, 2, 3, 4, 6, 7, 8, 11, 12, 15, 16)
                 for p in ("1", "1.5", "3", "8")]
        require(len(cases) == 264 and sum(cases) == 81, "tail coverage")


def capped_optimizer(b, m, Z, p):
    threshold = (Z-1)*slope(Z, b, m)
    if p >= threshold:
        return Z
    return bisect_root(lambda x: (x-1)*slope(x, b, m)-p, Decimal(1), Z)


def constrained_grid(q, M, counts):
    b, m = 1/q, M//2
    R = (q+1)/(2*q.sqrt())
    tol = Decimal("1e-46")

    def diagonal(x):
        return dot(kernel_coeffs(x, b, m), basis(x, b, m))

    # Check the saturation threshold independently by differencing B.
    sat = (R-1)*slope(R, b, m)
    h = Decimal("1e-24")
    numeric = (R-1)*(diagonal(R+h)-diagonal(R-h))/(2*h*diagonal(R))
    require(abs(sat-numeric) < Decimal("1e-42"), "saturation derivative")
    for order in (1, max(1, sat-h), max(1, sat), sat+1):
        opt = capped_optimizer(b, m, R, order)
        require((order < sat and 1 < opt < R and
                 abs((opt-1)*slope(opt, b, m)-order) < tol) or
                (order >= sat and opt == R), "saturation optimizer")

    rules = {}
    for Z in (R, (1+R)/2):
        end = 1/diagonal(Z)
        grid = [1+(Z-1)*i/64 for i in range(65)]
        masses = [1/diagonal(x) for x in grid]
        for p in (1, 2, 5):
            z0 = capped_optimizer(b, m, Z, p)
            free = 1/diagonal(z0)
            for eps in (Decimal(0), end/2, end+(free-end)/2, Decimal(1)):
                if eps <= end:
                    kind, z, alpha = "radius", Z, Decimal(0)
                elif eps >= free:
                    kind, z, alpha = "inactive", z0, Decimal(1)
                else:
                    kind = "active"
                    z = bisect_root(lambda x: eps*diagonal(x)-1, z0, Z)
                    s = (z-1)*slope(z, b, m)
                    alpha = p/s
                    require(z0 < z < Z and s > p and 0 < alpha < 1 and
                            abs(alpha*s-p) < tol, "weighted tangency")
                counts[kind] += 1
                coeff, B = kernel_coeffs(z, b, m), diagonal(z)

                def kernel(x):
                    return dot(coeff, basis(x, b, m))

                if z not in rules:
                    rules[z] = tail_rule(z, b, M, kernel, B)
                xs, weights = rules[z]
                # The remaining mass is mu, with zero tail and X_j mean [j=0].
                mix = eps*B if kind == "radius" else Decimal(1)
                require(0 <= mix <= 1+tol and mix*weights[-1] <= eps+tol
                        and max(xs) <= Z, "cap feasibility")
                cols = zip(*(basis(x, b, M) for x in xs))
                require(all(abs(mix*dot(col, weights)+(1-mix)*int(j == 0)
                                - int(j == 0)) < tol
                            for j, col in enumerate(cols) if j % 2 == 0),
                        "mixture moments")

                # Normalize the objective by (z-1)^p. Check complementary
                # slackness on the rule as well as domination off the nodes.
                def cost(x):
                    return (max(abs(x)-1, 0)/(z-1))**p

                def majorant(x):
                    return (1-alpha)*int(abs(x) > 1)+alpha*(kernel(x)/B)**2

                require(all(abs(majorant(x)-cost(x)) < tol for x in xs),
                        "dual contact")
                probes = grid + [Decimal(i)/16 for i in range(16)]
                require(all(majorant(t)+tol >= cost(t) for x in probes for t in (x, -x)),
                        "constrained majorant")
                norm2 = sum(c*c*(1+b if i else 1) for i, c in enumerate(coeff))/B**2
                primal = mix*dot(weights, list(map(cost, xs)))
                dual = (1-alpha)*eps+alpha*norm2
                target = min(eps, 1/B)
                require(abs(primal-target) < tol and abs(dual-target) < tol and
                        all(cost(x)*min(eps, mass) <= target+tol
                            for x, mass in zip(grid, masses)), "constrained equality")


def check_constrained():
    counts = Counter()
    with localcontext() as ctx:
        ctx.prec = 76
        for q in ("100", "5", "2", "1.01"):
            for M in (12, 2, 4, 7, 9, 11):
                constrained_grid(Decimal(q), M, counts)
    require(sum(counts.values()) == 576 and
            tuple(counts[k] for k in ("radius", "inactive", "active")) == (388, 144, 44),
            "cap coverage")


def log_kernel(q, M, u):
    # Full finite sum in closed form, scaled by exp(-2*m*u).
    b, m = 1/q, M//2
    L = (m+1)//2
    A = (1+b+(1-b)/tanh(u))/2
    B = 1+b-A
    geom = expm1(-4*L*u)/expm1(-4*u)
    small = exp(-2*m*u)
    low = 1 if m % 2 else 2
    total = (geom*(A*A+B*B*exp(-2*(m+low)*u))+2*L*A*B*small)/(1+b)
    return 2*m*u+log(total+(0 if m % 2 else small))


def scaled_tail(q, M, c):
    p = c*sqrt(M)
    U = log(q)/2

    def objective(x):
        u = x/sqrt(M)
        return 2*M*sinh(u/2)**2*exp(-log_kernel(q, M, u)/p)

    lo, hi = .001, U*sqrt(M)
    for _ in range(64):
        step = (hi-lo)/3
        if objective(lo+step) < objective(hi-step):
            lo += step
        else:
            hi -= step
    x = (lo+hi)/2
    require(abs(x-2*c) < .1, "tail location")
    u, b = x/sqrt(M), 1/q
    lead = 2*(M//2)*u-3*log(u)+log((1-b)**2/(16*(1+b)))
    require(abs(log_kernel(q, M, u)-lead) < 9*u, "kernel asymptotic")
    return objective(x)


def cms(q, M, tau):
    # Stream the roots of X_(l+1) - tau X_l. Compensate the cumulative
    # sum so rounding stays below the O(M^-2) midpoint tolerance.
    b, l = 1/q, M//2
    d = l+1
    mass = correction = first = last = peak = midpoint = 0.
    spacing = weight_error = residual = previous = 0.
    for i in range(d):
        phase = pi*(i+.5)
        v = phase/d
        for step in range(3):
            s, t = sin(v), cos(v)
            den = (1-b)**2+4*b*s*s
            err = (d*v-atan2((1-b)*t, (1+b)*s)
                   + atan2(tau*s, 1-tau*t)-phase)
            speed = d+(1-b*b)/den+tau*(t-tau)/(1-2*tau*t+tau*tau)
            if step < 2:
                v -= err/speed
        residual = max(residual, abs(err))
        f = 2*(1+b)*s*s/(pi*den)
        w = pi*f/speed
        if w <= 0 or v <= previous:
            raise AssertionError("positive ordered rule")
        y = w-correction
        total = mass+y
        correction = (total-mass)-y
        mass = total
        first += w*t
        last += w*cos(2*l*v)
        error = mass-cdf(q, v)
        midpoint = max(midpoint, abs(error-w/2))
        if .2 < v < pi-.2:
            if previous > .2:
                spacing = max(spacing, abs(v-previous-pi/l))
            weight_error = max(weight_error, abs(w-pi*f/l))
            peak = max(peak, M*s*max(abs(error), abs(error-w))/f)
        previous = v
    require(residual < 1e-9 and previous < pi, "phase roots")
    require(abs(mass-1) < 2e-13 and abs(first) < 1e-13, "phase weights")
    require(abs(last+(1-b)*b**(l-1)/2) < 1e-9, "highest cosine")
    require(max(spacing, weight_error)*l*l < 35, "interior spacing and weights")
    require(midpoint*M*M < 50, "CDF midpoint")
    return peak


def central_lower(q, M, c):
    p, d = c*sqrt(M), M//2+1
    d += 1-d % 2
    require(d % 2 and 2*d-1 >= M, "central degree")
    mass = 1/(1+(d-1)*(1+1/q)/2)
    v = angle(q, .5+(1-1/p)*mass/2)
    return -M*cos(v)*exp(log(mass/p)/p)


def check_uniform():
    for J in (8, 400):
        for p in (1, J/4, J-1, J, 2*J):
            for U in (0., .01, 1., 10.):
                u = min(U, 2*atanh(p/J)) if p < J else U

                def envelope(v):
                    return 2*sinh(v/2)**2*exp(-J*v/p)

                require(0 <= u <= U and
                        all(envelope(U*i/512) <= envelope(u)*(1+1e-13)
                            for i in range(513)), "uniform optimizer")
                require((u == U and J*tanh(u/2) <= p+1e-12) or
                        (u < U and abs(J*tanh(u/2)-p) < 1e-12), "uniform slope")


def check_phase():
    for a in (2., 4., 8.):
        if a <= sqrt(2*pi):
            crossing = None
        elif a < e*sqrt(2*pi):
            crossing = a/log(a*a/(2*pi))
        else:
            crossing = e*sqrt(pi/2)
        orders = (1., 4., 20.) if crossing is None else (
            crossing, .9*crossing, 1.1*crossing)
        for c in orders:
            x = min(a, 2*c)
            limit = x*x/2*exp(-x/c)
            if crossing is None:
                require(limit <= a*a/2 < pi, "core dominance")
            elif c == crossing:
                require(abs(limit-pi) < 1e-13, "phase crossing")
            else:
                require((limit-pi)*(c-crossing) > 0, "phase sides")
            # Maximize the actual finite kernel objective in sqrt(M)*u.
            previous = float("inf")
            for M in (10000, 1000000, 100000000):
                q, p = exp(2*a/sqrt(M)), c*sqrt(M)

                def finite(v):
                    u = v/sqrt(M)
                    return 2*M*sinh(u/2)**2*exp(-log_kernel(q, M, u)/p)

                lo, hi = 0., sqrt(M)*log(q)/2
                for _ in range(70):
                    step = (hi-lo)/3
                    if finite(lo+step) < finite(hi-step):
                        lo += step
                    else:
                        hi -= step
                peak = finite((lo+hi)/2)
                error = abs(peak/limit-1)
                require(error < previous, "finite phase convergence")
                previous = error
            core = central_lower(q, M, c)
            require(error < .002 and abs(hi-x) < .002 and
                    abs(max(core, peak)/max(pi, limit)-1) < .003, "two parameter limit")


def check_band():
    M, p, delta = 400, 20, .25
    d = M//2+1
    for q in (1.01, 2, 5):
        b = 1/q
        nodes, weights = [], []
        for i in range(d):
            lo, hi = i*pi/d, (i+1)*pi/d
            for _ in range(52):
                v = (lo+hi)/2
                if (-1)**i*mode(q, d, v) > 0:
                    lo = v
                else:
                    hi = v
            nodes.append(v)
            vals = basis(cos(v), b, d)[1:d]
            weights.append(1/(1+dot(vals, vals)/(1+b)))
        require(abs(fsum(weights)-1) < 1e-12 and
                all(abs(fsum(w*cos(j*v) for v, w in zip(nodes, weights))
                        - cosine_mean(b, j)) < 1e-12 for j in range(1, M+1)),
                "band Gaussian moments")
        # On the middle 1/p of every complete angular gap, all trace
        # nodes are separated by the cosine map's minimum slope in the band.
        left, right = pi/2-delta, pi/2+delta
        lower = mass = 0.
        for v, w in zip(nodes, nodes[1:]):
            if left <= v < w <= right:
                gap = w-v
                mid = (v+w)/2
                a, r = mid-gap/(2*p), mid+gap/(2*p)
                distance = cos(delta)*(1-1/p)*gap/2
                require(min(cos(v)-cos(a), cos(r)-cos(w)) >= distance,
                        "band midpoint")
                prob = cdf(q, r)-cdf(q, a)
                require(prob >= density(q, left)*gap/p, "band density")
                mass += prob
                lower += prob*(M*distance)**p
        require(mass > .006 and lower**(1/p) > .68*pi, "band lower bound")


def prescribed_nodes():
    # Isolate Jacobi eigenvalues by sign variations of leading minors.
    # Recover the first eigenvector component from the orthogonal basis.
    for M in (126, 127, 128, 129):
        n = M//2
        for v in (.31, .8, pi/2, 2.35):
            X = [float(x) for x in basis(Decimal(str(cos(v))), Decimal(".5"), n+1)]
            l = n if abs(X[n]) >= abs(X[n-1]) else n-1
            tau = X[l+1]/X[l]
            nodes, weights = [], []
            for i in range(l+1):
                lo, hi = -2-abs(tau), 2+abs(tau)
                for _ in range(56):
                    x = (lo+hi)/2
                    prev, cur = 1., 2*x
                    changes = int(cur < 0)
                    negative = cur < 0
                    for j in range(2, l+2):
                        prev, cur = cur, (2*x-(tau if j == l+1 else 0))*cur-(
                            1.5 if j == 2 else 1)*prev
                        if cur:
                            changes += (cur < 0) != negative
                            negative = cur < 0
                    if changes > i:
                        lo = x
                    else:
                        hi = x
                nodes.append(x)
                vals = basis(x, .5, l)[1:]
                weights.append(1/(1+dot(vals, vals)/1.5))
            idx = min(range(l+1), key=lambda i: abs(nodes[i]-cos(v)))
            require(abs(nodes[idx]-cos(v)) < 1e-14, "prescribed node")
            require(abs(sum(weights)-1) < 1e-12 and
                    abs(1/weights[idx]-1-dot(X[1:l+1], X[1:l+1])/1.5) < 1e-8,
                    "prescribed weight")
            mid = sum(weights[:idx])+weights[idx]/2
            require(abs(mid-cdf(2, v)) < 5/n**2, "prescribed midpoint")
            require(abs(tau) <= 1.1 or max(map(abs, nodes)) > 1, "exterior node")


def check_transition(q=2):
    critical = e*sqrt(pi/2)
    # Bracket the crossing using the finite objectives at the largest degree.
    below, above = .99*critical, 1.01*critical
    require(central_lower(q, 1000000, below) > scaled_tail(q, 1000000, below) and
            central_lower(q, 1000000, above) < scaled_tail(q, 1000000, above),
            "critical threshold")
    for M in (11, 12):
        for u in (.02, .3):
            z, b = Decimal(str(cosh(u))), 1/Decimal(q)
            B = dot(kernel_coeffs(z, b, M//2), basis(z, b, M//2))
            require(abs(log(float(B))-log_kernel(q, M, u)) < 1e-11, "finite kernel")
    for M in (10000, 1000000):
        for c in (2, critical, 5):
            tail_value, core = scaled_tail(q, M, c), central_lower(q, M, c)
            target = 2*c*c/e**2
            tol = .09 if M == 10000 else .016
            require(abs(tail_value/target-1) < tol and abs(core/pi-1) < tol,
                    "transition witnesses")
            require(abs(max(core, tail_value)/max(target, pi)-1) < tol, "phase limit")
        sample = max(cms(q, M, tau) for tau in (-.7, 0., .6))
        require(abs(sample-pi) < 35/M, "core displacement")
    if q == 5:
        for M in (9999, 10001):
            require(abs(cms(5, M, .25)-pi) < 35/M and
                    abs(central_lower(5, M, critical)/pi-1) < .09, "odd transition")


@lru_cache(None)
def legendre(n):
    # Gauss-Legendre nodes and weights on [0,1].
    rule = []
    for i in range(n):
        x = cos(pi*(i+.75)/(n+.5))
        for _ in range(8):
            a, b = 1., x
            for j in range(2, n+1):
                a, b = b, ((2*j-1)*x*b-(j-1)*a)/j
            derivative = n*(a-x*b)/(1-x*x)
            x -= b/derivative
        rule.append(((1+x)/2, 1/((1-x*x)*derivative**2)))
    return rule


def linear_solve(rows):
    # The Gram matrix is positive definite.
    for i, row in enumerate(rows):
        if row[i] <= 0:
            raise AssertionError("sine Gram pivot")
        for lower in rows[i+1:]:
            ratio = lower[i]/row[i]
            for j in range(i+1, len(row)):
                lower[j] -= ratio*row[j]
    answer = [0.]*len(rows)
    for i in reversed(range(len(rows))):
        answer[i] = (rows[i][-1]-dot(rows[i], answer))/rows[i][i]
    return answer


def cosine_mean(b, j):
    return 0 if j % 2 else -(1-b)*b**(j//2-1)/2


def equal_weights(M, q, perturb):
    b = 1/q
    scale = M*(1+(1-b)*M)**2
    N = ceil(6*scale)
    size = M+(1-b)**2*M**3
    require(6*size <= N+1e-10 and N <= 12*size+1, "node count")
    L = 3+M

    def mass(x):
        correction = (sin(L*x)/(2*L)-sin((L-2)*x)/(4*(L-2))
                      - sin((L+2)*x)/(4*(L+2)))
        return cdf(q, x)+perturb*correction

    def g(x):
        return density(q, x)+perturb*sin(x)**2*cos(L*x)

    edges, lengths, angles = [0.], [], []
    for i in range(1, N+1):
        lo, hi = edges[-1], pi
        rank = i/N
        x = min(pi, lo+lengths[-1]) if lengths else pi/2
        if i == N:
            x = pi
        else:
            for _ in range(55):
                err = mass(x)-rank
                if abs(err) < 2e-15:
                    break
                if err < 0:
                    lo = x
                else:
                    hi = x
                trial = x-err/g(x)
                x = trial if lo < trial < hi else (lo+hi)/2
        left = edges[-1]
        h = x-left
        lengths.append(h)
        edges.append(x)
        total = moment = 0.
        for u, w in legendre(32):
            y = left+h*u
            weight = w*g(y)
            total += weight
            moment += y*weight
        angles.append(moment/total)
    require(max(abs(mass(x)-i/N) for i, x in enumerate(edges)) < 1e-13, "cell ranks")
    require(.1 < max(lengths)/(1/N+((1-b)**2/N)**(1/3)) < 5, "cell scale")
    degrees = range(1, M+1)

    def moment_residual():
        return [cosine_mean(b, j)-fsum(cos(j*x) for x in angles)/N for j in degrees]

    for _ in range(10):
        residual = moment_residual()
        if max(map(abs, residual)) < 1e-13:
            break
        # Product-to-sum forms the normal equations in O(N M).
        squares = [h*h for h in lengths]
        C = [sum(w*cos(j*x) for w, x in zip(squares, angles)) for j in range(2*M+1)]
        rows = [[(C[abs(i-j)]-C[i+j])/2 for j in degrees]
                + [-N*residual[i-1]/i] for i in degrees]
        coeff = linear_solve(rows)
        angles = [x+w*sum(a*sin(j*x) for j, a in enumerate(coeff, 1))
                  for x, w in zip(angles, squares)]
        require(all(edges[i] < x < edges[i+1] for i, x in enumerate(angles)), "cell margins")
    residual = moment_residual()
    require(max(map(abs, residual)) < 2e-13, "equal moments")
    require(angles[0] < 4*pi/M and all(edges[i] < x < edges[i+1]
                                       for i, x in enumerate(angles)), "ordered nodes")
    if perturb:
        # CDF slicing in the trace coordinate.
        cuts = [0.]+angles+[pi]
        trace_cost = 0.
        for i, (left, right) in enumerate(zip(cuts, cuts[1:])):
            for u, w in legendre(32):
                x = left+(right-left)*u
                trace_cost += (right-left)*w*abs(cdf(q, x)-i/N)*sin(x)
        require(M*trace_cost > .01 and
                sum(cos(L*x) for x in angles)/N-cosine_mean(b, L) > .02, "equal witness")
    h = max(1, M//4)
    ix = range((h+1)//2, h+1)
    values = [mode(q, j, angles[0]) for j in ix]
    require(min(x/(1+(1-b)*j) for x, j in zip(values, ix)) > .5, "edge modes")
    lower = sum(values)**2/((1+b)*len(ix))
    empirical_square = fsum(sum(mode(q, j, x) for j in ix)**2 for x in angles)/N
    require(abs(empirical_square-(1+b)*len(ix)) < 1e-10 and
            abs(lower*empirical_square-sum(values)**2) < 1e-8, "square integral")
    require(.0001*scale < lower <= N+1e-12, "necessity square")


def check_equal(M=4, q=5):
    count = 0
    for perturb in (0, .08):
        equal_weights(M, q, perturb)
        count += 1
    return count


def check_odd():
    product = eta_product({1: 3, 7: 3}, 20)
    for m in range(1, 21):
        if m % 7:
            require(trace(3, 7, m, 7) == new_trace(3, 7, m, 7) == product[m],
                    "odd eta coefficient")
    for k in (3, 5, 7, 9, 11):
        for m in (1, 3, 5, 9, 11):
            require(new_trace(k, 8, m, 4) == 0, "odd cancellation")
    for N, conductor in ((4, 4), (8, 4), (7, 7)):
        for k in (3, 5, 7, 9, 11):
            for m in range(1, 21):
                if gcd(m, N) != 1:
                    continue
                r = isqrt(m)
                main = (F(trace_character(conductor, r)*(k-1)*psi(N)*r**(k-2), 12)
                        if r*r == m else 0)
                error = abs(trace(k, N, m, conductor)-main)
                require(error/m**((k-1)/2) <= 162*m**3*sqrt(N)*len(divisors(N)),
                        "odd trace error")
                if k != 3:
                    continue
                for t in range(-isqrt(4*m-1), isqrt(4*m-1)+1):
                    disc = 4*m-t*t
                    for f in range(1, isqrt(disc)+1):
                        delta, rem = divmod(disc, f*f)
                        if rem or delta % 4 not in (0, 3):
                            continue
                        g = gcd(f, N)
                        lifts = {x % N for x in range(g*N) if not (x*x-t*x+m) % (g*N)}
                        require(set(elliptic(N, g, t, m)) == lifts, "odd lifts")
                for a in divisors(m):
                    d = m//a
                    for c in divisors(N):
                        h = gcd(c, N//c)
                        if (a-d) % h or (N//conductor) % h:
                            continue
                        ys = [x for x in range(N) if (x-a) % c == (x-d) % (N//c) == 0]
                        require(len(ys) == h and len({trace_character(conductor, x)
                                                      for x in ys}) == 1, "odd cusp")
    for r in (2, 3, 5, 7):
        for h in range(1, 8):
            for a in range(h+1):
                factor = sum(t*(r**(h-i)+r**(h-i-1) if h > i else 1)
                             for i, t in enumerate((1, -2, 1)) if i <= h-a)
                if r == 2 and h == a+1 and a:
                    require(factor == 0, "local cancellation")
                else:
                    require(factor*(h+1)**2 >= r**h, "local lower bound")


def matrix_product(A, B):
    columns = list(zip(*B))
    return [[dot(row, col) for col in columns] for row in A]


def level_one_spectrum(k, j, gap):
    # Triangular basis Delta^i E4^((k-12i)/4), truncated through q^(2d).
    d = k//12
    size = 2*d+1
    eisenstein = [1]+[240*sum(r**3 for r in divisors(i)) for i in range(1, size)]
    delta = eta_product({1: 24}, size-1)
    forms = []
    for i in range(1, d+1):
        f = [1]
        for factor in [delta]*i+[eisenstein]*((k-12*i)//4):
            f = mul(f, factor)[:size]
        forms.append(f)
    coeff = list(zip(*forms))
    Q = 2**(k-1)
    action = []
    for i in range(1, d+1):
        require(coeff[i][i-1] == 1, "triangular basis")
        action.append([coeff[2*i][r]+(Q*coeff[i//2][r] if i % 2 == 0 else 0)
                       - sum(coeff[i][h]*row[r] for h, row in enumerate(action))
                       for r in range(d)])
    identity = [[int(i == r) for i in range(d)] for r in range(d)]
    prev, now = identity, action
    for _ in range(1, j):
        prev, now = now, [[x-Q*y for x, y in zip(A, B)]
                          for A, B in zip(matrix_product(action, now), prev)]
    power = 2**((k-1)*j//2)
    require(abs(F(sum(now[i][i] for i in range(d)), d*power)-F(1, 2**(j//2))) == gap,
            "prime power trace")
    # Newton identities followed by sign isolation in normalized trace.
    powers, matrix = [d], identity
    for _ in range(d):
        matrix = matrix_product(matrix, action)
        powers.append(sum(matrix[i][i] for i in range(d)))
    poly = [1]
    for r in range(1, d+1):
        num = -sum(poly[r-i]*powers[i] for i in range(1, r+1))
        require(num % r == 0, "Newton identities")
        poly.append(num//r)
    poly = [v/2**((k+1)*i/2) for i, v in enumerate(poly)][::-1]
    angles = []
    for i in range(-1024, 1024):
        lo, hi = i/1024, (i+1)/1024
        if value(poly, lo)*value(poly, hi) < 0:
            angles.append(acos(bisect_root(lambda x: value(poly, x), lo, hi)))
    angles.reverse()
    require(len(angles) == d, "real spectrum")
    J = j+1
    moment = sum(sin(J*x)/sin(x) for x in angles)/d
    require(abs(abs(moment-2**(-j/2))-float(gap)) < 1e-10, "spectral gap")
    samples = []
    for i, x in enumerate(angles):
        lo, hi = angle(2, i/d), angle(2, (i+1)/d)
        zero = min(hi, max(lo, x))
        for left, right in ((lo, zero), (zero, hi)):
            if left == right:
                continue
            for u, w in legendre(96):
                v = left+(right-left)*u
                samples.append((v, x, density(2, v)*(right-left)*w))
    require(abs(sum(w for v, x, w in samples)-1) < 1e-13, "spectral integration")
    for a in (1, 2):
        distances = [(abs(v-x) if a == 1 else abs(cos(v)-cos(x)), w, min(J, 1/sin(v))**a)
                     for v, x, w in samples]
        lip = J**2//2 if a == 1 else j*J*(j+2)//3
        w1 = sum(y*w for y, w, f in distances)
        require(lip*w1 >= gap, "spectral Lipschitz")
        for p in (3/(3-a), 4):
            s = p/(p-1)
            wp = sum(w*y**p for y, w, f in distances)**(1/p)
            norm = sum(w*f**s for y, w, f in distances)**(1/s)
            require(wp >= w1 and 4*J*norm*wp >= gap, "spectral Holder")


def check_arithmetic():
    for j in (4, 6, 8, 10, 12):
        m, z = 2**j, 2**(j//2)
        K, radius = int(4*pi*z), ceil(m**(1/6))
        discrepancies = []
        for k in range(K-radius, K+radius+1):
            if k % 2:
                continue
            dim = k//12-(k % 12 == 2)
            gap = abs(F(new_trace(k, 1, m), dim*z**(k-1))-F(1, z))
            discrepancies.append((float(gap)*k**(1/3), k, gap))
        scaled, k, gap = max(discrepancies)
        require(scaled > .05, "arithmetic window")
        if j in (4, 6):
            require(k == (48 if j == 4 else 100), "spectral weight")
            level_one_spectrum(k, j, gap)


def check_two_point():
    small = [10**(-5+4*i/39) for i in range(40)]
    angles = ([0.]+small+[.11+(pi-.22)*i/199 for i in range(200)]
              + [pi-x for x in reversed(small)]+[pi])
    previous_norm = {}
    for j in (1, 2, 9, 32, 127, 512):
        J = j+1
        freq = range(-j, J, 2)
        require(sum(i*i for i in freq) == j*J*(j+2)//3, "trace derivative")
        values = [fsum(cos(h*x) for h in freq) for x in angles]
        for a, coords in ((1, angles), (2, list(map(cos, angles)))):
            for v, x, g in zip(angles[1:-1], coords[1:-1], values[1:-1]):
                factor = 4*J*min(J, 1/sin(v))**a
                require(all(abs(g-h) <= factor*abs(x-y)+1e-9
                            for h, y in zip(values, coords)), "two point")
            if j < 32:
                continue
            critical_p = 3/(3-a)
            critical_s = critical_p/(critical_p-1)
            exponent = a/3
            # The critical integral over [1/J,1] is log J. Taking the
            # conjugate norm gives the log-log power when J ~ log k.
            require(critical_p == (1.5 if a == 1 else 3) and
                    abs(log(J)**(1/critical_s)-log(J)**exponent) < 1e-13,
                    "critical logarithm")
            samples = []
            derivative = gap = 0.
            step = pi/(64*J)
            for i in range(64*J):
                v = (i+.5)*step
                w = density(2, v)*step
                deriv = (J*cos(J*v)-sin(J*v)/tan(v))/sin(v)**a
                derivative += w*(abs(deriv)/J)**critical_s
                # Monotone transport with atoms at both endpoints.
                y = min(pi, max(0., 1.4*v-.5))
                gy = J if y == 0 else (-1)**j*J if y == pi else sin(J*y)/sin(y)
                gap += w*abs(sin(J*v)/sin(v)-gy)
                delta = abs(v-y) if a == 1 else abs(cos(v)-cos(y))
                samples.append((w, delta, min(J, 1/sin(v))**a))
            require(.1 < derivative/log(J) < 20, "critical derivative")
            # Estimate the log power from successive norms of the derivative
            # divided by J. Allow for finite-degree bias in the slope.
            norm = derivative**(1/critical_s)
            if a in previous_norm:
                prev_J, prev_norm = previous_norm[a]
                slope = log(norm/prev_norm)/log(log(J)/log(prev_J))
                require(abs(slope-exponent) < .2*slope, "critical logarithm")
            previous_norm[a] = J, norm
            for p in (1, critical_p, 4, float("inf")):
                s = float("inf") if p == 1 else 1 if p == float("inf") else p/(p-1)

                def weighted_norm(index, order):
                    if order == float("inf"):
                        return max(row[index] for row in samples)
                    return sum(row[0]*row[index]**order for row in samples)**(1/order)

                bound = 4*J*weighted_norm(1, p)*weighted_norm(2, s)
                require(gap <= bound, "endpoint Holder")


def add(*terms):
    result = Counter()
    for factor, poly in terms:
        for degree, value in poly.items():
            result[degree] += factor * value
    return {d: v for d, v in result.items() if v}


def shift(poly, step):
    return {d + step: v for d, v in poly.items()}


def algebra():
    # Ordinary integer polynomials, and their Laurent images t=(z+1/z)/2.
    u = [{0: 1}, {1: 2}]
    for j in range(2, 101):
        u.append(add((2, shift(u[-1], 1)), (-1, u[-2])))
    laurent = [{0: 1}]
    for j in range(1, 101):
        prev = laurent[-1]
        laurent.append(add((1, shift(prev, 1)), (1, shift(prev, -1)),
                           (-1, laurent[-2] if j > 1 else {})))
        require(laurent[j] == dict.fromkeys(range(-j, j + 1, 2), 1), j)
    for j in range(4, 101):
        m = j - 1
        p = add((1, u[j]), (-2, u[j-2]), (1, u[j-4]))
        require(p == add((4, shift(u[j-2], 2)), (-4, u[j-2])), ("P", j))
        dp = {d-1: d*v for d, v in p.items() if d}
        require(dp == add((4, shift(u[m-1], 1)), (2*m, u[m]),
                        (-2*m, u[m-2])), ("derivative", j))
        dz = add((2, shift(laurent[m-1], 1)), (2, shift(laurent[m-1], -1)),
                 (2*m, laurent[m]), (-2*m, laurent[m-2]))
        require(sum(map(abs, dz.values())) == sum(dz.values()) == 8*m, ("sharp derivative", j))
        angular = add((1, laurent[j]), (-2, laurent[j-2]), (1, laurent[j-4]))
        require(angular == {j: 1, -j: 1, j-2: -1, 2-j: -1}, ("Laurent", j))
        require(sum(abs(d*v) for d, v in angular.items()) <= 4*j, j)
        for ell in (2, 3, 5, 7, 11):
            b = F(1, ell)
            a = [F(sum(ell**d for d in range(j-2*h+1)), ell**(j-h))
                 for h in range(3)]
            require(a[0]-2*a[1]+a[2] == (1-b)*(1-b**m), ("A", ell, j))
            # Fourier coefficients of KM from the Poisson kernel in 2 theta.
            def km_cos(d):
                if not d:
                    return 1
                return 0 if d % 2 else (b-1)*b**(abs(d)//2-1)/2
            moment = sum(v*km_cos(d) for d, v in angular.items())
            u_mean = sum(km_cos(d) for d in laurent[j])
            require(u_mean == (0 if j % 2 else b**(j//2)), ("KM U", ell, j))
            require(moment == (0 if j % 2 else b**(j//2)*(ell-1)**2), j)
    print("PASS exact polynomial, derivative, A and KM checks, 4 <= j <= 100")


def series_bessel(q, x):
    """Positive integer order. Use guard digits for cancellation at large x."""
    with localcontext() as ctx:
        ctx.prec = 100
        z = Decimal.from_float(x) / 2
        term = Decimal(1)
        for i in range(1, q + 1):
            term *= z / i
        value = term
        a = 0
        while True:
            a += 1
            term *= -z*z / (a * (q + a))
            value += term
            if a > x and abs(term) < Decimal("1e-65"):
                return float(value)


def fourier_grid(A, B, cutoff):
    """Trapezoidal transform of F(t)=(1+0.4*t)*bump(t), u=j/B >= 0."""
    # t=i/A and u=j/B give the DFT phase -2*pi*i*j/(A*B).
    size = A*B
    roots = [cexp(-2j*pi*i/size) for i in range(size)]
    samples = [0.0]*size
    for i in range(1 - A, A):
        samples[i] = (1 + 0.4*i/A)*bump(i/A)/A

    def transform(row):
        n = len(row)
        step = size//n
        if n % 2:  # Odd parts of the two grid sizes are just 3 and 9.
            return [sum(v*roots[(i*j % n)*step] for i, v in enumerate(row))
                    for j in range(n)]
        even = transform(row[::2])
        odd = transform(row[1::2])
        for j in range(n//2):
            odd[j] *= roots[j*step]
        return ([x + y for x, y in zip(even, odd)]
                + [x - y for x, y in zip(even, odd)])

    grid = transform(samples)
    for j in range(B*cutoff + 1):
        yield j/B, grid[j]


def poisson_rhs(grid, B, K, Y, x, s):
    def integrand(u, ft):
        v = 2*pi*u/Y
        return ft * cexp(-1j*K*v) * (2j*sin(x*sin(v-s)))

    values = [integrand(u, ft) for u, ft in grid]
    values.extend(integrand(-u, ft.conjugate()) for u, ft in grid if u)
    return complex(fsum(z.real for z in values),
                   fsum(z.imag for z in values)) / (2*Y*B)


def poisson_checks():
    cases = ((13, 4.25, 13.5, 0.0), (16, 6.5, 19.0, 0.21),
             (19, 5.75, 48.0, pi/2), (27, 8.25, 31.0, -0.38),
             (18.375, 5.5, 18.25, 0.0))  # A nonintegral joint window center.
    direct = []
    for K, Y, x, s in cases:
        total = 0j
        for q in range(1, ceil(K + Y) + 1, 2):
            t = (q - K)/Y
            if abs(t) < 1:
                total += (1 + 0.4*t)*bump(t)*cexp(-1j*q*s)*series_bessel(q, x)
        require(abs(total/Y) > 1e-6, ("small Poisson reference", K))
        direct.append(total/Y)
    for A, B, cutoff in ((768, 32, 192), (1536, 48, 256)):
        grid = list(fourier_grid(A, B, cutoff))
        errors = []
        for case, lhs in zip(cases, direct):
            rhs = poisson_rhs(grid, B, *case)
            rel = abs(rhs - lhs) / abs(lhs)
            require(rel < 1e-12, ("eq (34)", A, case, lhs, rhs, rel))
            Y = case[1]
            require(abs(Y*rhs - lhs)/abs(lhs) > 1, ("missing Jacobian", case))
            errors.append(rel)
        print(f"PASS eq (34), 1/(2Y), grid {A=}, {B=}, {cutoff=}, "
              f"relative deviations " + " ".join(f"{v:.3g}" for v in errors))


ONE_THIRD = F(1, 3)
ONE_SIXTH = F(1, 6)


def margins(t, joint):
    """All returned expressions are affine on each tested segment."""
    if joint:
        delta = F(1, 9) + 2*t
        span = ONE_THIRD - t
        theta = ONE_THIRD + t
        alpha = 2*ONE_THIRD + 4*t
        w, rho = t, t/8
    else:
        delta = span = t
        w = delta - ONE_SIXTH
        theta = ONE_THIRD + w/2
        alpha = F(5, 6)
        rho = min(w, ONE_THIRD - delta)/8
    eta = 1 - 3*delta + w
    kappa = w/4
    loss = rho/4
    eps0, xi = loss/4, loss/1000
    b = eps0/20
    removal = (alpha - theta + span)/2 - ONE_THIRD
    near = ONE_SIXTH + 3*(2*delta - w)/4 - alpha/2
    require(removal == (t if joint else w/4), ("removal", t))
    require(near == (t/4 if joint else 3*w/4), ("near", t))
    result = {
        "delta positive": delta, "short": ONE_THIRD - delta,
        "theta lower": theta - ONE_THIRD, "theta upper": 1 - theta,
        "moment span": theta - span, "T grows": alpha, "diagonal": 1 - alpha,
        "E shrinks": 2*delta - w, "shift vs KE": 1 - 2*delta + w - ONE_THIRD,
        "eta": eta, "kappa": kappa, "cutoff": delta - kappa,
        "cosine": w - 2*kappa, "rho": rho,
        "removal": removal - loss - rho, "other c": near - loss - rho,
        "nearest c": ONE_SIXTH - rho, "Airy variation": ONE_THIRD - delta - rho,
        "Airy tails": ONE_SIXTH - rho, "resonant cutoff": alpha - loss - rho,
        "large r0": (2 - alpha)/2 - loss - rho,
        "denominator": 2*ONE_THIRD - delta - loss - rho,
        "divisor bound": F(1, 4) - loss/16,
        "moment eps": loss - eps0/2 - b, "xi": xi,
        "xi absolute": F(1, 100) - xi, "xi eps": eps0/100 - xi,
        "xi theta": (3*theta - 1)/10 - xi, "C < K": theta - 3*xi,
        "stationary remainder": (5*theta - 1 - 11*xi)/2,
        "zero frequency": eps0/4 - 3*xi, "box I": 2*theta - 5*xi,
        "box II": 3*theta - 1 - 6*xi, "Minkowski": eps0 - 4*b - eps0/4,
    }
    if joint:
        require(span - delta == F(2, 9) - 3*t, "count exponent")
        result.update({"packing": span - delta, "span upper": ONE_THIRD - span,
                       "exception fraction": removal - loss - rho - t/2})
    return result


def exponent_checks():
    for joint, a, b in ((False, ONE_SIXTH, F(1, 4)), (False, F(1, 4), ONE_THIRD),
                        (True, F(0), F(1, 36))):
        left, right = margins(a, joint), margins(b, joint)
        mid = margins((a + b)/2, joint)
        for name, v in mid.items():
            require(left[name] >= 0 and right[name] >= 0 and v > 0
                  and 2*v == left[name] + right[name], (joint, a, b, name))
            if joint or b == F(1, 4):
                require(right[name] > 0, ("included endpoint", b, name))
        print(f"PASS {len(mid)} rational affine margins, "
              + ("joint tau" if joint else "single delta") + f" between {a} and {b}")


def nearest_checks():
    # Exact tests include half-integer ties, excluded exact resonances,
    # and off-diagonal points with x=Z. Scale x0/Z by rational surrogates.
    ties = exact = shifted = others = 0
    for R in (1, 2, 5):
        for ratio in (F(39, 40), F(1), F(41, 40)):
            for u in range(1, 321):
                z = ratio*u/R
                star = floor(z + F(1, 2))
                ties += abs(z - star) == F(1, 2)
                seen = []
                for c in range(max(1, ceil(F(7*u, 8*R))), floor(F(9*u, 8*R)) + 1):
                    d = abs(u - R*c)
                    if not d:
                        exact += 1
                        continue
                    require(abs(ratio*u/(R*c) - 1) == abs(z - c)/c, "shift identity")
                    if c == star:
                        shifted += z == c
                    else:
                        others += 1
                        require(abs(z - c) >= F(1, 2), "nearest exclusion")
                        seen.append(abs(z - c))
                require(len(seen) <= 2*(u//8), "integer count")
                require(all(v >= F(i, 4) for i, v in enumerate(sorted(seen), 1)),
                      "ordered distances")
    require((ties, exact, shifted, others) == (188, 1632, 26, 61878), "nearest coverage")
    print(f"PASS nearest geometry, {ties=}, {exact=}, {shifted=}, {others=}")


def gcd_sums():
    # A strict upper enclosure for each radical, in units of 2**(-64).
    # Squared comparisons on integers certify every prefix, without floats.
    scale = 1 << 64
    count = 0
    for ell in (2, 3, 5, 7):
        for r in (0, 1, 2, 3, 6, 11, 24, 50):
            power = ell**r
            groups = Counter()
            total = 0
            for x in range(1, 8193):
                a, y = 0, x
                while y % ell == 0:
                    y //= ell
                    a += 1
                g = gcd(x*x, power)
                require(g == ell**min(2*a, r), ("valuation", ell, r, x))
                term = isqrt((g*scale**2)//x) + 1
                groups[a] += term
                total += term
                require(groups[a]**2 <= 4*x*scale**2, ("group", ell, r, x))
                require(total**2 <= 4*x*(len(groups)*scale)**2, (ell, r, x))
                count += 1
            require(sum(groups.values()) == total, "valuation partition")
    print("PASS exact upper enclosures for", count, "gcd sums and valuation groups")


@cache
def primes(n):
    return tuple(p for p in range(2, n+1) if n % p == 0 and
                 all(p % d for d in range(2, isqrt(p)+1)))


def reduced_masses(n, level):
    """Six times the class masses by t >= 0 and gcd(content, level)."""
    stop = isqrt(4*n - 1) + 1
    masses = {g: [0]*stop for g in divisors(level)}
    # D = t^2 - 4n = b^2 - 4ac. For each a, join b to t mod 2a,
    # stopping each progression as soon as c < a. Include imprimitive forms.
    for a in range(1, isqrt(4*n//3) + 1):
        rows = {}
        for b in range(a + 1):
            v = b*b + 4*n
            rows.setdefault(v % (4*a), []).append((b, v, gcd(a, b, level)))
        for t0 in range(min(2*a, stop)):
            for b, v, ab in rows.get(t0*t0 % (4*a), ()):
                for t in range(t0, stop, 2*a):
                    c = (v - t*t)//(4*a)
                    if c < a:
                        break
                    # Both signs of b in the interior, one on the boundary.
                    # Stabilizer orders 3 at a=b=c and 2 at a=c, b=0.
                    if a == c:
                        weight = 2 if b == a else (3 if b == 0 else 6)
                    else:
                        weight = 6 if b == 0 or b == a else 12
                    masses[gcd(ab, c)][t] += weight
    return masses


@cache
def local_factor(p, lifted, t, n):
    modulus = p*p if lifted else p
    roots = sum((x*x - t*x + n) % modulus == 0 for x in range(p))
    return (p + 1 if lifted else 1)*roots


@cache
def es_coefficients(n, level):
    """Direct squarefree Eichler-Selberg coefficients, independent of Petersson."""
    require(gcd(n, level) == 1 and prod(primes(level)) == level, ("ES domain", n, level))
    masses = reduced_masses(n, level)
    levels = divisors(level)
    coefficients = {}
    for d in levels:
        for space, subtract in (("new", 2), ("full", 0)):
            ps = primes(d)
            scalar = prod(p + 1 - subtract for p in ps)
            hyper = prod(2 - subtract for p in ps)
            elliptic = [0]*len(masses[1])
            for g, row in masses.items():
                for t, mass in enumerate(row):
                    if mass:
                        elliptic[t] += mass*prod(
                            local_factor(p, g % p == 0, t % (p*p), n % (p*p)) - subtract
                            for p in ps)
            coefficients[space, d] = (scalar, hyper, *elliptic)

    # Check the full-space computation against oldform multiplicity term
    # by term, in integers, before any floating-point signs or smoothing.
    for d in levels:
        mult = {m: len(divisors(d//m)) for m in divisors(d)}
        require(sum(w*mobius(m) for m, w in mult.items()) == 1,
              ("level factor", d))
        require(all(v == sum(w*coefficients["new", m][i] for m, w in mult.items())
                  for i, v in enumerate(coefficients["full", d])), ("oldforms", n, d))
    return coefficients


def smoothed_traces(ell, r, level, window):
    n = ell**r
    root = sqrt(n)
    scalar = fsum(w*(k - 1) for k, w in window)/(12*root) if r % 2 == 0 else 0
    hyper = fsum(w*(0.5 if 2*a == r else 1)*(ell**a/root)**(k - 1)
                 for a in range(r//2 + 1) for k, w in window)
    # Pair t and -t. For even k the two sines agree. The stored masses
    # include the factor six but do not include this pairing.
    kernel = []
    for t in range(isqrt(4*n - 1) + 1):
        angle = acos(t/(2*root))
        avg = fsum(w*sin((k - 1)*angle) for k, w in window)
        kernel.append((2 if t else 1)*avg/(6*sqrt(4*n - t*t)))
    return {key: a*scalar - b*hyper - fsum(v*z for v, z in zip(row, kernel, strict=True))
            for key, (a, b, *row) in es_coefficients(n, level).items()}


def known_traces():
    # First four a_ell come from the one-dimensional eta products of
    # Section 10.4. At weight 12 level 2 there are just two copies of Delta.
    cases = ((1, 12, 2, -24, 1, 1), (2, 8, 3, 12, 1, 1),
             (3, 6, 2, -6, 1, 1), (6, 4, 5, 6, 1, 1), (2, 12, 3, 252, 0, 2))
    for level, k, ell, coeff, new, full in cases:
        for r, eigenvalue in enumerate((1, coeff, coeff**2 - ell**(k - 1))):
            traces = smoothed_traces(ell, r, level, [(k, 1)])
            for space, dim in (("new", new), ("full", full)):
                target = dim*eigenvalue/(ell**r)**((k - 1)/2)
                require(abs(traces[space, level] - target) < 1e-11,
                      ("known trace", space, level, k, ell, r))
    print("PASS Eichler-Selberg vs eta products and oldforms at 1, ell, ell^2")


def class_sums(n, level):
    return es_coefficients(n, level)["new", level][2:]


def exact_trace(n, level, k):
    # Small k reference, multiplied throughout by 12.
    total = 0
    if isqrt(n)**2 == n:
        total = (k-1)*phi(level)*n**(k//2-1)
    for t, value in enumerate(class_sums(n, level)):
        prev, cur = 0, 1
        for _ in range(k-2):
            prev, cur = cur, t*cur-n*prev
        total -= (2 if t else 1)*cur*value
    if level == 1:
        total -= 6*sum(min(d, n//d)**(k-1) for d in range(1, n+1) if n % d == 0)
    require(total % 12 == 0, ("integrality", n, level, k))
    return total//12


def normalized_trace(n, level, k):
    root = sqrt(n)
    scalar = 0
    if isqrt(n)**2 == n:
        scalar = (k-1)*phi(level)/(12*root)
    hyper = 0
    if level == 1:
        hyper = fsum((0.5 if d*d == n else 1)*(d/root)**(k-1)
                     for d in range(1, isqrt(n)+1) if n % d == 0)
    # sin((k-1)*theta)/(2*sqrt(n)*sin(theta)) = sin(...)/sqrt(4*n-t^2).
    return scalar - hyper - fsum(
        (2 if t else 1)*value*sin((k-1)*acos(t/(2*root)))/sqrt(4*n-t*t)
        for t, value in enumerate(class_sums(n, level)) if value)/6


def small_traces():
    # Four one-dimensional spaces generated by eta products.
    for level, k, exponent in ((1, 12, 24), (2, 8, 8), (3, 6, 6), (6, 4, 2)):
        coeff = eta_product({d: exponent for d in divisors(level)}, 64)[1:]
        for n, expected in enumerate(coeff, 1):
            if gcd(n, level) == 1:
                require(exact_trace(n, level, k) == expected, ("eta trace", n, level, k))
                observed = normalized_trace(n, level, k)
                require(abs(observed-expected/n**((k-1)/2)) < 1e-10, (level, n))
    print("PASS integer and floating Eichler-Selberg vs eta products, N=1,2,3,6")


def bump(x):
    return exp(-1/(1-x*x)) if abs(x) < 1 else 0


def bessel(order, x, factor=4):
    # Midpoint trapezoid on [0,pi], first aliased order >= 7*order.
    size = factor*order
    return fsum(cos(order*t-x*sin(t))
                for t in ((i+0.5)*pi/size for i in range(size)))/size


def experiment(ell, j, level, delta=0.30):
    n = ell**j
    x = 4*pi*sqrt(n)
    K = floor(x)
    H = K**delta
    norm = fsum(bump(i/4096) for i in range(-4096, 4097))/4096
    window = [(k, (-1)**(k//2)*bump((k-1-K)/H)/(norm*H))
              for k in range(ceil(K+1-H), floor(K+1+H)+1) if k % 2 == 0]
    jk = bessel(K, x)
    require(jk > 0 and abs(jk-bessel(K, x, 8)) < 1e-11, ("Bessel", K))
    main = K*jk/(2*pi)
    values = [fsum(w*normalized_trace(n//ell**(2*h), level, k)
                   for k, w in window)/main for h in range(3)]
    observed = values[0] - 2*values[1] + values[2]
    mu = mobius(level)
    predicted = mu*(1-1/ell)*(1-ell**(1-j))
    print(f"{level:2} {ell:3} {j:3} {K:7} {len(window):3} "
          + " ".join(f"{v:9.5f}" for v in values)
          + f" {observed:9.5f} {predicted:9.5f} {observed/predicted:8.4f}",
          flush=True)
    require(all(mu*v > 0 for v in values), ("trace sign", ell, j, level))
    require(mu*observed > 0, ("second difference sign", ell, j, level))
    return abs(observed/predicted-1)


def short_experiment(ell, j, level):
    x = 4*pi*sqrt(ell**j)
    K = floor(x)
    H = K**0.19
    mass = fsum(bump(i/4096) for i in range(-4096, 4097))/4096
    window = [(k, (-1)**(k//2)*bump((k - 1 - K)/H)/(mass*H))
              for k in range(ceil(K + 1 - H), floor(K + 1 + H) + 1) if k % 2 == 0]
    jk = bessel(K, x, 4)
    require(jk > 0 and abs(jk - bessel(K, x, 8)) < 1e-11, ("Bessel", K))
    scale = K*jk/(2*pi)
    traces = [smoothed_traces(ell, j - 2*h, level, window) for h in range(3)]
    for space, d in (("new", 1), ("new", level), ("full", level)):
        a, b, c = (row[space, d]/scale for row in traces)
        value = a - 2*b + c
        sign = 1 if space == "full" else mobius(d)
        target = sign*(1 - 1/ell)*(1 - ell**(1 - j))
        print(f"{space:4} {d:2} {ell:3} {j:3} {K:6} {len(window):2} "
              f"{value:10.6f} {target:10.6f} {value/target:8.4f}")
        require(value*target > 0, ("second difference sign", space, d, ell, j))
        yield (space, d, ell), value/target


def trace_checks():
    print("Eichler-Selberg, delta=0.19, signed second difference / (K J_K(x0)/(2 pi))")
    print("type  N ell   j      K  #     second     target    ratio")
    ratios = {}
    for ell, level, js in ((2, 3, range(15, 21)), (3, 2, range(9, 14)),
                           (5, 6, range(6, 10))):
        for j in js:
            for key, ratio in short_experiment(ell, j, level):
                ratios.setdefault(key, []).append(ratio)
    # Empirical regression limits only. These very short windows contain
    # four to seven weights. Report the scatter as well as the mean bias.
    worst = max(abs(r - 1) for row in ratios.values() for r in row)
    bias = max(abs(fsum(row)/len(row) - 1) for row in ratios.values())
    require(worst < 0.75 and bias < 0.35, ("finite ES comparisons", worst, bias))
    print(f"PASS {sum(map(len, ratios.values()))} signs, max relative deviation "
          f"{worst:.2%}, max family mean deviation {bias:.2%}")
    print("PASS direct full-space coefficients vs oldforms and level factor +1, N=2,3,6")


def check_three_traces():
    algebra()
    exponent_checks()
    nearest_checks()
    poisson_checks()
    known_traces()
    trace_checks()
    gcd_sums()
    small_traces()
    print("Signed smoothed traces divided by K J_K(x)/(2 pi)")
    print(" N ell   j       K   #       h=0       h=1       h=2    second    target    ratio")
    families = ((2, range(13, 21), (1, 3)), (3, range(8, 14), (1, 2)),
                (5, range(6, 10), (6,)))
    all_errors, last_two = [], []
    for ell, js, levels in families:
        for level in levels:
            errors = [experiment(ell, j, level) for j in js]
            all_errors.extend(errors)
            last_two.extend(errors[-2:])
            # Empirical regression tolerances only. Keep the small windows.
            require(max(errors) < 0.40, ("finite range", ell, level, errors))
            require(max(errors[-2:]) < 0.10, ("last two", ell, level, errors))
    print(f"PASS {len(all_errors)} signs, max relative deviation {max(all_errors):.2%}, "
          f"max over last two per family {max(last_two):.2%}")


# Mutation cases
# Each replacement must be unique in the implementation. Recompile in a
# separate namespace so cached traces and the baseline counter stay isolated.
def mutation_tests():
    source = Path(__file__).read_text(encoding="ascii").split("# Mutation cases")[0]
    cases = [
        ("(-2, u[j-2])", "(-1, u[j-2])", algebra, "P"),
        ("(2*m, u[m])", "(m, u[m])", algebra, "derivative"),
        ("== 8*m,", "== 7*m,", algebra, "sharp derivative"),
        ("(1-b)*(1-b**m)", "(1-b)*(1+b**m)", algebra, "A"),
        ("3*(2*delta - w)/4", "2*(2*delta - w)/4", exponent_checks, "near"),
        ("(alpha - theta + span)", "(alpha - theta + delta)", exponent_checks, "removal"),
        ("/ (2*Y*B)", "/ (2*B)", poisson_checks, "eq (34)"),
        ("if c == star:", "if c == star + 1:", nearest_checks, "nearest exclusion"),
        ("sum(w*mobius(m) for m, w in mult.items())", "mobius(d)",
         known_traces, "level factor"),
        ("ell**min(2*a, r)", "ell**min(a, r)", gcd_sums, "valuation"),
        ("4*x*scale**2", "x*scale**2", gcd_sums, "group"),
        ("return total//12", "return total//12+1", small_traces, "eta trace"),
        ("total -= gegenbauer", "total += gegenbauer", check_hecke, "fractional trace"),
        ("2 if a == b else 1", "1", check_hecke, "fractional trace"),
        ("total += sum(divisors(m))", "total += 0", check_hecke, "eta coefficient"),
        ("chi(isqrt(m)) * F", "-chi(isqrt(m)) * F", check_hecke, "fractional trace"),
        ("3: 3, 4: 2", "3: 1, 4: 2", check_hecke, "unit weights"),
        ("return sum(mobius(j) *", "return int(n == 2) + sum(mobius(j) *", check_hecke, "new"),
        ("divisors(level) if d % conductor == 0", "divisors(level)", check_hecke, "test character"),
        ("return total.numerator", "return total.numerator + int((k, level, m) == (12, 1, 2))",
         check_hecke, "eta coefficient"),
        ("(N*g) == 0", "N == 0", check_sheets, "elliptic lines"),
        ("total += chi(y)*phi(g)", "total += chi(y)", check_sheets, "cusp sheets"),
        ("order = f-e", "order = f-e-1", check_adjoint, "cusp order"),
        ("reverse[j][i] += m*chi[a].conjugate()", "reverse[j][i] += m*chi[a]",
         check_adjoint, "reverse matrix"),
        ("1 + F(1, q) if j", "1 - F(1, q) if j", check_basis, "X norm"),
        ("b[i] -= c", "b[i] += c", check_basis, "X norm"),
        ("factor = q-1 if", "factor = q+1 if", check_basis, "product"),
        ("6*5**(j//2)", "6*4**(j//2)", check_basis, "equal weights"),
        ("(1-1/q)*cos(v)*sin(n*v)", "0", check_angles, "angular X"),
        ("return 1/pi", "return 0", check_angles, "arcsine density"),
        ("v/pi-(1-b)*series", "v/pi+(1-b)*series", check_angles, "interior CDF"),
        ("if k == 0:", "if k < 0:", check_reflection, "constant branch"),
        ("(2*k+2-i, -1)", "(2*k+2-i, 0)", check_reflection, "reflected coefficient"),
        ("(2*k+2-i, -1)", "(2*k+2-i, 1)", check_reflection, "reflected coefficient"),
        ("1.5, -2*mass", "1.5, 0", check_edge, "compensated mass"),
        ("L = M+3", "L = M+2", check_cutoff, "cutoff frequencies"),
        ("range(m % 2, m+1, 2)", "range(1-m % 2, m+1, 2)", check_rules, "kernel mass"),
        ("weight = F(dot(lagrange", "weight = 2*F(dot(lagrange", check_rules, "kernel mass"),
        ("F(a, z+q+1)", "F(a, z+q+2)", check_rules, "kernel mass"),
        ("return 1+(q+1)*sum", "return 1-(q+1)*sum", check_rules, "Moore equality"),
        ("return 2*sum(q**i", "return 3*sum(q**i", check_rules, "Moore equality"),
        ("(tau0-tau)/(1-tau)", "tau/(1-tau)", check_graphs, "retained mass"),
        ("if j != v:", "if j != w:", check_graphs, "integer walk identity"),
        ("1 + i*a, sign*b", "1 + i*a + int(a == 2 and i == 5), sign*b", lps_5_13, "LPS determinant"),
        ("result[i].add(n-i+v)", "result[i].add(i+v)", check_switch, "undirected"),
        ("tr-sign*r**(k-2)", "tr+sign*r**(k-2)", check_bounds, "X moments"),
        ("eps = .01*H", "eps = 0", check_reflection, "reflection mass"),
        ("if j % e == 0]", "if False]", check_adjoint, "sheet candidates"),
        ("lam = F(dot(v, w), dot(v, v))", "lam = F(5954926, 1000000)",
         check_graphs, "switch residual"),
        ("if v > pi/2:", "if q == 2: return v/pi\n    if v > pi/2:",
         check_angles, "interior CDF"),
        ("z = R if station(R) <= 0", "z = R if station(R) >= 0", check_tail, "tail optimizer"),
        ("target = top/B", "target = top/B**2", check_tail, "tail equality"),
        ("top*(kernel(x)/B)**2", "top*(kernel(x)/B)**4", check_tail, "dual majorant"),
        ("critical = e*sqrt(pi/2)", "critical = e*sqrt(pi)", check_transition, "critical threshold"),
        ("target = 2*c*c/e**2", "target = c*c/e**2", check_transition, "transition witnesses"),
        ("scale = M*(1+(1-b)*M)**2", "scale = M", check_equal, "node count"),
        ("lower = sum(values)**2", "lower = sum(values)**4", check_equal, "square integral"),
        ("(0, 1, 1, -1, 1, -1, -1)", "(0, 1, 1, -1, 1, -1, 1)", check_odd, "weight parity"),
        ("new_trace(k, 8, m, 4)", "trace(k, 8, m, 4)", check_odd, "odd cancellation"),
        ("factor = 4*J*min", "factor = .1*J*min", check_two_point, "two point"),
        ("exponent = a/3", "exponent = a/2", check_two_point, "critical logarithm"),
        ("alpha = p/s", "alpha = p/(2*s)", check_constrained, "weighted tangency"),
        ("threshold = (Z-1)*slope", "threshold = Z*slope", check_constrained, "saturation optimizer"),
        ("(1-alpha)*int(abs(x) > 1)", "(1-alpha)", check_constrained, "dual contact"),
        ("mix = eps*B", "mix = eps/B", check_constrained, "constrained equality"),
        ("a/log(a*a/(2*pi))", "a/log(a*a/pi)", check_phase, "phase crossing"),
        ("2*atanh(p/J)", "atanh(p/J)", check_uniform, "uniform optimizer"),
        ("cos(delta)*(1-1/p)*gap/2", "cos(delta)*(1+1/p)*gap/2", check_band, "band midpoint"),
    ]
    for before, after, test, expected in cases:
        require(source.count(before) == 1 and before != after, ("mutation target", before))
        namespace = {}
        exec(compile(source.replace(before, after), "<mutation>", "exec"), namespace)
        try:
            namespace[test.__name__]()
        except AssertionError as err:
            reason = err.args[0]
            require((reason[0] if isinstance(reason, tuple) else reason) == expected,
                    ("unexpected rejection", before, reason))
            continue
        raise AssertionError(("surviving mutation", before, after))
    return len(cases)


def run_worker(task):
    if task == "equal":
        equal_weight_count = 0
        for M in (4, 9, 16):
            for q in (1, 1.01, 1+1/M, 1.5, 2, 5, 13):
                equal_weight_count += check_equal(M, q)
        require(equal_weight_count == 42, "equal-weight coverage")
    elif task == "constrained":
        check_constrained()
        check_uniform()
        check_phase()
        check_band()
    elif task == "tail":
        check_tail()
        prescribed_nodes()
    else:
        check_transition(int(task))
    print(checks)


def worker_count(task):
    # Anonymous subprocess pipes also work where named pipes are restricted.
    from subprocess import check_output
    return int(check_output([sys.executable, "-I", "-S", "-W", "error", "-B",
                             __file__, "--worker", task]))


def main():
    from concurrent.futures import ThreadPoolExecutor

    with ThreadPoolExecutor(max_workers=6) as pool:
        counts = pool.map(worker_count, ("2", "5", "13", "equal", "tail", "constrained"))
        rejected = run_serial()
        total = checks+sum(counts)
    print(f"PASS {total} checks including {rejected} rejected mutations")


def run_serial():
    check_basis()
    check_rules()
    check_reflection()
    check_cutoff()
    check_switch()
    check_graphs()
    check_hecke()
    check_bounds()
    check_sheets()
    check_adjoint()
    check_angles()
    check_edge()
    check_linear()
    check_scales()
    check_odd()
    check_arithmetic()
    check_two_point()
    check_three_traces()
    return mutation_tests()


if __name__ == "__main__":
    if len(sys.argv) == 3 and sys.argv[1] == "--worker":
        run_worker(sys.argv[2])
    else:
        main()
