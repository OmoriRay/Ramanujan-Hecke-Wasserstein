"""Finite certificates and numerical diagnostics. Run with Python 3.10+."""
from cmath import exp as cexp
from collections import Counter, deque
from decimal import Decimal, localcontext
from fractions import Fraction as F
from functools import lru_cache
from math import acos, atan2, comb, cos, cosh, exp, gcd, hypot, isqrt, pi, sin, sqrt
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
    if conductor == 5:
        return (0, 1, -1, -1, 1)[x % 5]
    return (0, 1, 0, -1, 0, -1, 0, 1)[x % 8]


@lru_cache(None)
def trace(k, level, m, conductor=1):
    require(conductor in (1, 5, 8) and level % conductor == 0, "test character")

    def chi(x):
        return trace_character(conductor, x)

    require(k % 2 == 0 and k >= 2 and gcd(m, level) == 1, "trace input")
    total = F(0)
    if isqrt(m) ** 2 == m:
        total += chi(isqrt(m)) * F((k - 1) * psi(level) * m ** (k // 2 - 1), 12)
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
    count = 0
    for k, level, powers in forms:
        coeff = eta_product(powers, 125)
        for m in list(range(1, 42)) + [49, 64, 81, 121, 125]:
            if gcd(m, level) != 1:
                continue
            expected = coeff[m]
            require(trace(k, level, m) == new_trace(k, level, m) == expected,
                    ("eta coefficient", k, level, m, expected, trace(k, level, m)))
            count += 1
            if level == 11 and m % 2:
                require(trace(2, 22, m) == 2 * expected, ("old", m))
                require(new_trace(2, 22, m) == 0, ("new", m))
        for prime in (2, 3, 5):
            if level % prime == 0:
                continue
            for j in (2, 3):
                require(coeff[prime ** j] == gegenbauer(
                    coeff[prime], prime ** (k - 1), j), ("recurrence", level))
    require(count >= 183, "eta coverage")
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



# Mutation cases
# Each replacement must be unique in the implementation. Recompile in a
# separate namespace so cached traces and the baseline counter stay isolated.
def mutation_tests():
    source = Path(__file__).read_text(encoding="ascii").split("# Mutation cases")[0]
    cases = [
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


def main():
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
    rejected = mutation_tests()
    print(f"PASS {checks} checks including {rejected} rejected mutations")


if __name__ == "__main__":
    main()
