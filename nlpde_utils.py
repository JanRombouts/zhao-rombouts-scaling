#### Utility functions for the nonlocal advection-diffusion equations, bifurcations, eigenvalues etc.

import numpy as np
from scipy.linalg import eig
from scipy.optimize import fsolve, approx_fprime
from scipy.integrate import quad
import pandas as pd

def cheb(N):
    """ From Trefethen's book. Returns Chebyshev differentiation matrix and collocation points.
    This is on [-1, 1], so may need rescaling if you are using another interval. """
    x = np.cos(np.pi*np.linspace(0, N, N+1)/N)
    D = np.zeros((N+1, N+1))
    for i in range(N+1):
        for j in range(N+1):
            if i==j:
                if i==0:
                    D[i,j] = (2*N**2+1)/6
                elif i==N:
                    D[i,j] = -(2*N**2+1)/6
                else:
                    D[i,j] = -x[j]/2/(1-x[j]**2)
            else:
                ci = 1
                if i==0 or i==N:
                    ci=2
                cj = 1
                if j==0 or j==N:
                    cj=2
                D[i,j] = ci/cj * (-1)**(i+j)/(x[i]-x[j])

    return D, x


def clencurt(N):
    """ returns a vector with weights w and the interpolation points x, to determine the integral of a function.
    this is from Trefethen's book.
    So the dot product between w and f(x) gives a spectral approximation to the integral of f over the interval [-1, 1]
    Note: have to rescale for other intervals. """

    theta = np.pi*np.linspace(0, N, N+1)/N
    x = np.cos(theta)
    w = np.zeros(N+1)
    ii = np.arange(1, N)
    v = np.ones(N-1)
    if N%2==0:
        w[0]=1/(N**2-1)
        w[-1]=w[0]
        for k in range(1, N//2):
            v = v-2*np.cos(2*k*theta[ii])/(4*k**2-1)
        v = v - np.cos(N*theta[ii])/(N**2-1)
    else:
        w[0] = 1/N**2
        w[-1]=w[0]
        for k in range(1, (N-1)//2+1):
            v = v-2*np.cos(2*k*theta[ii])/(4*k**2-1)
    w[ii]=2*v/N
    return w,x

def pj(j,x):
    """ returns polynomial interpolating a function that is zero at all values of the vector x, but one at x[j]
    We use this to set up the matrix of the nonlocal operator."""
    pp= lambda xxx: np.prod([xxx-x[k] for k in range(len(x)) if k != j], )/np.prod([x[j]-x[k] for k in range(len(x)) if k!=j])
    return np.vectorize(pp)
    
    
def get_A_cheb(x, g, L, method='quad'):
    """ returns the matrix corresponding to the discretiation of the nonlocal operator.
    x is the vector of interpolation points (comes from the function cheb, for example). g is a function that corresponds to the interaction kernel (on positive values). x has length N+1
    The entry A_{ij} is given by integral from 0 to L of g(y-x[i])*pj(y), where pj is the polynomial interpolating a delta function at xj. 
    If method is quad, we compute these integrals numerically using scipy's quad. It can be quite slow for large N.
    If method is clencurt, the entry A_{ij} is approximated as g(x[j]-x[i])*wj, what it would be if the integral was computed using clenshaw curtis quadrature. In this case we can also directly work with matrices and we don't loop through every entry. 
    """
    N = len(x)-1

    if method=='quad':
        A = np.zeros((N+1,N+1))
        for i in range(N+1):
            for j in range(N+1):
                # set A_{ij} here
                A[i,j] = quad(lambda t: -g(x[i]-t)*pj(j,x)(t), 0, x[i])[0] + quad(lambda t: g(t-x[i])*pj(j,x)(t), x[i],L)[0]
    else:
        ### using matrices, hopefully faster
        XX = np.tile(x.reshape((1, -1)), (len(x),1)) ### each row is the X vector
        YY = XX - XX.T
        A = np.sign(YY) * g(abs(YY))
        # don't forget to multiply by the weights of the clenshaw curtis if needed
        w,_ = clencurt(N)
        w *=L/2
        A = A @ np.diag(w)
    return A

## Bessel function analysis
from scipy.special import jv, jvp, jnp_zeros

# basis functions
def phi(m,n,r,theta, normalized=0):
    # m: angular, n: radial
    
    # get the nth root of derivative of Bessel function J_m'
    k = jnp_zeros(m,n)[-1]
    if normalized:
        factor2=0
        nf = np.sqrt(np.pi/2*2**factor2*(1-m**2/k**2)*jv(m,k)**2)
    else:
        nf=1
    return jv(m, k*r)*np.sin(m*theta)/nf
    
def phib(m,n,r,theta, normalized=0):
    # m: angular, n: radial
    # get the nth root of derivative of Bessel function J_m'
    k = jnp_zeros(m,n)[-1]
    if normalized:
        if m==0:
            factor2=1
        else:
            factor2=0
        nf = np.sqrt(np.pi*2**factor2* 1/2*(1-m**2/k**2)*jv(m,k)**2)
    else:
        nf=1
    return jv(m, k*r)*np.cos(m*theta)/nf
  
def k_to_mnt(k,M,N):
    # given k and M, N, return the indices (m,n) and whether it is sin or cos
    # k starts from zero
    if k>=N*(2*M+1):
        print('index of basis function out of range')
        return None
    elif k<N:
        return (0,k+1,'cos')
    else:
        kk = k - N
        m = kk // (2*N) + 1
        nn = kk % (2*N)
        if nn % 2==0:
            return (m,nn//2+1,'sin')
        else:
            return (m,nn//2+1,'cos')

def kth_basisfunction(k, M, N, normalized=0):
    # returns the kth basis function of a set with M angular, N radial modes
    mnt = k_to_mnt(k,M,N)
    if mnt is None:
        return None
    else:
        m,n,t = mnt
        if t == 'sin':
            return (lambda r, th:phi(m,n, r, th, normalized), f'phi {m}, {n}')
        else:
            return (lambda r, th:phib(m,n, r, th, normalized), f'phib {m}, {n}')

def reconstruct(r, theta, coefs, normalized=False):
    # given a dictionary of coefficients of form (m,n, t): coef
    # t is 'cos' or 'sin'
    # output value
    res = 0
    for mnt,c in coefs.items():
        m,n,t = mnt
        if t=='sin':
            res += phi(m,n,r,theta, normalized)*c
        else:
            res += phib(m,n,r,theta, normalized)*c
    return res

# methods to obtain the coefficients of the Bessel-Fourier expansion
# first method: using a least squares fit
def getcoeffs_ls(xx, yy, zz, Mmax=10, Nmax=5, normalized=0):
    # assume that we are going to deal with a circle
    centerx= (xx.max() +xx.min())/2
    centery=  (yy.max() +yy.min())/2
    
    R0 = xx.max()-centerx
    

    RR = ((xx-centerx)**2 + (yy-centery)**2)**0.5
    ThTh = np.arctan2(yy-centery, xx-centerx)
    
    # keep only things inside circle
    #### if there are already NaNs, we assume a mask has already been set
    if np.any(np.isnan(zz)):
        circlemask = ~np.isnan(zz)
    else:
        circlemask = (RR<=R0)
    ZZ = zz.copy()
    ZZ[~circlemask]=np.nan
    
    # substract the constant component
    ZZ -= np.nanmean(ZZ)
    
    # set up the least squares problem.

    # the vector of 'y-values'
    Z1 = ZZ.ravel()
    R1 = RR.ravel()
    Th1 = ThTh.ravel()
    circlemask1 = circlemask.ravel()
    
    # keep only things that were inside the circle
    Z1 = Z1[circlemask1]
    R1 = R1[circlemask1]
    Th1 = Th1[circlemask1]

    # the matrix of 'x values' is computed
    # total basis functions used
    tot_basis = Nmax*(2*Mmax+1)

    A = np.zeros((len(Z1), tot_basis))
    # fill up the matrix A
    # column wise to avoid having to call the kth basis function too much
    for col in range(tot_basis):
        f,_ = kth_basisfunction(col, Mmax, Nmax, normalized)
        A[:,col] = f(R1/R0, Th1)
    
    # X is the vector of coefficients
    X = np.linalg.lstsq(A, Z1, rcond=None)[0]
    return X


def coeffs_todataframe(X, M, N):
    # given array of coefficients and the maximal modes angular and radial used, 
    # transform to data frame
    datarows = []
    for k in range(len(X)):
        m,n,t = k_to_mnt(k, M, N)
        datarows.append([m, n, t, X[k]])
    df = pd.DataFrame(datarows, columns=['m', 'n', 't', 'coef'])
    # also return dataframe that gets rid of cosine and sine and gives the power per mode
    df2 = df.groupby(['m', 'n'], as_index=False)['coef'].agg(lambda x: np.sqrt(np.sum(x**2)))

    return df, df2


def transform_coeffs_magnitudeangle(df):
    """ Takes dataframe with columns m, n, t, coef where t is sine or cosine. 
    Returns dataframe with m, n, c, phi. Representation sum_{mn} c_mn J_m(k_mn r) cos(mtheta + phi_mn)"""

    def tr(x):
        x = x.set_index('t')
        if 'sin' in x.index:
            c = np.sqrt(x.loc['cos', 'coef']**2 + x.loc['sin', 'coef']**2)
            phi = -np.arctan2(x.loc['sin', 'coef'], x.loc['cos', 'coef'])
        else:
            c = abs(x.loc['cos', 'coef'])
            phi = np.arctan2(0, x.loc['cos','coef'])
        return pd.Series([c, phi], index=['c', 'phi'])
    return df.groupby(['m', 'n'], as_index=False).apply(tr)
def transform_sincos(df):
    """ Inverse of the function above. """
    dfnew = df.copy()
    dfnew['cos'] = dfnew['c'] * np.cos(dfnew['phi'])
    dfnew['sin'] = dfnew['c'] * np.sin(dfnew['phi'])
    dfnew= dfnew[['m','n', 'cos','sin']].set_index(['m', 'n']).stack()
    dfnew.index.names = ['m', 'n','t']
    dfnew.name = 'coef'
    return dfnew.reset_index()


