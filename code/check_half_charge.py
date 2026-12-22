"""Half-charge correlations of square-grid dimers from the full-plane inverse
Kasteleyn matrix, compared with the separated-point formula of the paper.
Faces are indexed by Z^2; the vertex (x,y) is the lower left corner of face (x,y)."""
import itertools, math
import numpy as np

N = 600
_x, _w = np.polynomial.legendre.leggauss(N)
PHI = np.concatenate([_x*np.pi/2, _x*np.pi/2+np.pi])
WT = np.concatenate([_w, _w])*np.pi/2/(2*np.pi)
c = 2j*np.cos(PHI)
r = np.sqrt(c*c-4+0j)
z1, z2 = (-c+r)/2, (-c-r)/2
ins = np.abs(z1) < np.abs(z2)
zi, zo = np.where(ins, z1, z2), np.where(ins, z2, z1)
_cache = {}
def G(x, y):
    """inverse of the operator with weight 1 on horizontal, i on vertical edges"""
    k = (abs(x), abs(y))
    if k not in _cache:
        _cache[k] = np.sum(WT*np.exp(1j*k[1]*PHI)*zi**k[0]/(zi-zo))
    return _cache[k]

def cls(z): return (z[0] % 2, z[1] % 2)      # A=(0,0) D=(1,1) B+=(1,0) B-=(0,1)
RES = {(0,0): 0.0, (1,1): 0.5, (1,0): 0.25, (0,1): -0.25}

def path(p, q):
    """edges crossed on an L-shaped path of faces, and the sign from the residues"""
    x, y = p; e = []; sg = 1
    while (x, y) != q:
        if x != q[0]:
            nx = x+(1 if q[0] > x else -1); X = max(x, nx)
            e.append(((X, y), (X, y+1))); n = (nx, y)
        else:
            ny = y+(1 if q[1] > y else -1); Y = max(y, ny)
            e.append(((x, Y), (x+1, Y))); n = (x, ny)
        if {cls((x, y)), cls(n)} == {(1,1), (0,1)}: sg = -sg
        x, y = n
    return e, sg

def corr(pts):
    E = []; sg = 1
    for i in range(0, len(pts), 2):
        e, s = path(pts[i], pts[i+1]); E += e; sg *= s
    B = [a if (a[0]+a[1]) % 2 == 0 else b for a, b in E]
    W = [b if (a[0]+a[1]) % 2 == 0 else a for a, b in E]
    cnt = {}
    for e in E: cnt[e] = cnt.get(e, 0)+1
    assert max(cnt.values()) == 1
    K = [1 if b[1] == w[1] else 1j for b, w in zip(B, W)]
    M = np.array([[K[i]*G(B[i][0]-W[j][0], B[i][1]-W[j][1]) for j in range(len(E))] for i in range(len(E))])
    return sg*np.linalg.det(np.eye(len(E))-2*M)

ZP = -0.1654211437004509                     # zeta'(-1)
g2 = 2**(-0.25)*2**(1/6)*math.exp(6*ZP)       # g^2, with G(1/2)G(3/2)=2^(1/12)e^{3 zeta'(-1)}
def coulomb(pts):
    s = 0
    for ep in itertools.product((1, -1), repeat=len(pts)):
        if sum(ep): continue
        t = np.exp(-1j*np.pi*sum(a*RES[cls(z)] for a, z in zip(ep, pts)))
        for i in range(len(pts)):
            for j in range(i):
                t *= math.dist(pts[i], pts[j])**(ep[i]*ep[j]/2)
        s += t
    return g2**(len(pts)/2)*s

if __name__ == "__main__":
    print("edge probability", (G(1, 0)).real, "g^2 =", g2)
    base = {"AA": [(0,0,0,0), (2,1,0,0)], "AB": [(0,0,0,0), (2,1,1,0)], "AD": [(0,0,0,0), (2,1,1,1)],
      "AAAA": [(0,0,0,0), (2,0,0,0), (0,2,0,0), (3,3,0,0)],
      "AADD": [(0,0,0,0), (2,0,0,0), (0,2,1,1), (3,3,1,1)],
      "ADAD": [(0,0,0,0), (2,0,1,1), (0,2,0,0), (3,3,1,1)],
      "ABDC": [(0,0,0,0), (2,0,1,0), (0,2,1,1), (3,3,0,1)],
      "BBCA": [(0,0,1,0), (2,0,1,0), (0,2,0,1), (3,3,0,0)],
      "AAAAAA": [(0,0,0,0), (2,0,0,0), (0,2,0,0), (3,2,0,0), (0,4,0,0), (2,5,0,0)]}
    for name, b in base.items():
        for n in (4, 8, 16):
            pts = [(n*a+u, n*d+v) for a, d, u, v in b]
            v, f = corr(pts), coulomb(pts)
            print(f"{name:7s} n={n:3d}  exact {v.real:+.9f} (imag {abs(v.imag):.0e})  formula {f.real:+.9f}  ratio {(v.real/f.real if abs(f.real)>1e-12 else float('nan')):.6f}")
    print("adjacent-class identity E[Y(c)A(v)] = s1 s2/sqrt2")
    for c_, v_ in [((1,0),(4,2)), ((1,0),(6,6)), ((0,1),(4,6))]:
        nb = [(c_[0]-1,c_[1]),(c_[0]+1,c_[1])] if c_[1] % 2 == 0 else [(c_[0],c_[1]-1),(c_[0],c_[1]+1)]
        s = [math.sqrt(corr([a, v_]).real) for a in nb]
        print(c_, v_, corr([c_, v_]).real, s[0]*s[1]/math.sqrt(2))
