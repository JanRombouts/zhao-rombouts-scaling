import numpy as np
from scipy.integrate import quad, solve_ivp

from scipy.fft import fft, ifft, fft2, ifft2

########
#### Module containing the classes and methods to solve the nonlocal PDEs.
#### Also includes functions that are used in steady state solving, eigenvalue determination, etc. 
########


##### Some general functions used in different classes

def Phi1(x):
    # piecewise constant discretization
    return (x<=1) & (x>0)
def Phi2(x):
    return np.maximum(0, 1-abs(x-1/2))
    

    
def get_kernelweights_1d(G, L, N, R, phiN=1):
    """ creates the weight vector for one dimension.
    G is a function (the vector version of the kernel - in 1d this means sign change)
    R is the cutoff distance we use for the kernel
    L is the domain size
    N is domain discretization
    phiN is 1 or 2, 1 for pcw constant, 2 for pcw linear
    """
    h = L/N
    M = int(R/h)+1 # to determine which coefficients will be nonzero
    if phiN==1:
        lmin = M-1
        lmax = M
        Phi = Phi1
    else:
        lmin=M
        lmax=M+1
        Phi=Phi2
        
    w = np.zeros(lmin + lmax + 1)
    for i in range(-lmin, lmax+1):
        if phiN==1: # integration domain...
            w[i+lmin] = quad(lambda r: G(r)*Phi(r/h+i), -h*i, (1-i)*h)[0] # use scipy's quadrature here
        elif phiN==2:
            w[i+lmin] = quad(lambda r: G(r)*Phi(r/h+i), h*(-i-1/2), (3/2-i)*h)[0]
            
    Vcol = np.zeros(N)
    Vcol[:lmax] = w[-lmax:]
    Vcol[-lmin-1:] = w[:lmin+1]

    return w, Vcol, [lmin, lmax]

def get_kernelweights_2d(G, L, N, R, phiN=1, method='gerisch', int_tol=1e-2, Nr=50):
    """ in 2d. We use by default the method of Gerisch 2010. Returns two matrices wx and wy as well as Vx, Vy and also the kmin, kmax etc. 
    G is the non-vector version
    R is the cutoff distance we use for the nonlocal interaction.
    phiN indicates whether we use piecewise constant or linear interpolation for the density.
    method indicates how we calculate the weights w_{k,l}. With 'scipy', we use dblquad to calculate the double integral.
    with 'gerisch', we use the method in the paper by Gerisch 2010 directly. 
    Note 'gerisch' method works only with phiN=2. 
    int_tol is used in dblquad if scipy method is used
    Nr is used in gerisch method for discretization of the weight integrals.
    """

    h = L/N
    
    M = int(R/h)+1 # to determine which coefficients will be nonzero

    #### the x-components
    # k is the first index which corresponds to y-values
    # l is the second index, x values
    
    if phiN==1:
        Phi = Phi1
        xkmin=M
        xkmax=M
        xlmin = M-1
        xlmax = M
        ykmin=M-1
        ykmax=M
        ylmin = M
        ylmax = M
    else:
        Phi = Phi2
        xkmin=M
        xkmax=M
        xlmin = M
        xlmax = M+1
        ykmin=M
        ykmax=M+1
        ylmin = M
        ylmax = M
        
    # put in lists, will be returned by the function
    xkl = [xkmin, xkmax, xlmin, xlmax]
    ykl = [ykmin, ykmax, ylmin, ylmax]

    wx = np.zeros((xkmin+xkmax+1, xlmin + xlmax + 1))
    wy = np.zeros((ykmin+ykmax+1, ylmin + ylmax + 1))
    
    # now compute the values of w_{k,l} using integration in 2D.
    # if using scipy, we use dblquad for each different w_k,l and we adapt the integration domain separately. 
    # gerisch method discretized the disk first, and then iterates over the integration points and updates w_k,l as we go.
    if method=='gerisch':
        # disk is discretized. 
        hr = R/Nr # r_m values from 0 to N*hr=R
        rmv = hr*np.arange(Nr+1)
        # theta values depend on r to obtain good coverage of the disk
        thetamnv = {} # keep as dictionary because not square. key is m and then there is an array
        for m in range(Nr+1):
            Ntheta = np.max([10, np.round(2*np.pi*rmv[m]/hr)]) # how many in the angular direction
            htheta = 2*np.pi/Ntheta
            thetamnv[m]= htheta*np.arange(1, Ntheta+1) # start from 1
        
        # now perform the algorithm indicated in Gerisch - works only for piecewise linear interpolant (Phi2)
        for m in range(Nr+1):
            for n in range(len(thetamnv[m])):
                r = rmv[m]
                theta = thetamnv[m][n]
                
                # for wx
                k = int(np.floor(r*np.sin(theta)/h))
                delta2 = r*np.sin(theta)/h-k
                l = int(np.floor(r*np.cos(theta)/h + 1/2))
                delta1 = r*np.cos(theta)/h+1/2-l
                # update w
                xi = 1
                if m==0 or m==Nr:
                    xi=1./2
                Ntheta = len(thetamnv[m])
                gamma = xi*hr*2*np.pi/Ntheta*r*np.cos(theta)*G(r)
                
                wx[k+xkmin, l+xlmin] += gamma*(1-delta1)*(1-delta2)
                wx[k+xkmin, l+xlmin+1] += gamma*delta1*(1-delta2)
                wx[k+xkmin+1, l+xlmin+1] += gamma*delta1*delta2
                wx[k+xkmin+1, l+xlmin] += gamma*(1-delta1)*delta2
                
                # for wy
                k = int(np.floor(r*np.sin(theta)/h+1/2))
                delta2 = r*np.sin(theta)/h+1/2-k
                l = int(np.floor(r*np.cos(theta)/h))
                delta1 = r*np.cos(theta)/h-l

                gamma = xi*hr*2*np.pi/Ntheta*r*np.sin(theta)*G(r)
                
                wy[k+ykmin, l+ylmin] += gamma*(1-delta1)*(1-delta2)
                wy[k+ykmin, l+ylmin+1] += gamma*delta1*(1-delta2)
                wy[k+ykmin+1, l+ylmin+1] += gamma*delta1*delta2
                wy[k+ykmin+1, l+ylmin] += gamma*(1-delta1)*delta2

    elif method=='gerisch2':
        # for testing purposes... computationally inefficient.
        hr = R/Nr # r_m values from 0 to N*hr=R
        rmv = hr*np.arange(Nr+1)
        # theta values depend on r to obtain good coverage of the disk
        thetamnv = {} # keep as dictionary because not square. key is m and then there is an array
        for m in range(Nr+1):
            Ntheta = np.max([10, np.round(2*np.pi*rmv[m]/hr)]) # how many in the angular direction
            htheta = 2*np.pi/Ntheta
            thetamnv[m]= htheta*np.arange(1, Ntheta+1) # start from 1
            
        # integrate over the w_{k,l} and perform the integration
        for k in range(-xkmin, xkmax+1):
            for l in range(-xlmin, xlmax+1):
                for m in range(Nr+1):
                    for n in range(len(thetamnv[m])):
                        xi=1
                        if m==0 or m==Nr:
                            xi=1/2
                        Ntheta = len(thetamnv[m])
                        r = rmv[m]
                        theta = thetamnv[m][n]
                        wx[k+xkmin,l+xlmin] += hr*r*self.G(r)*2*np.pi/Ntheta*np.cos(theta)*xi*self.Phi2(-l+1+r*np.cos(theta)/h)*self.Phi2(-k+1/2+r*np.sin(theta)/h)
                        
        ## wy
        for k in range(-ykmin, ykmax+1):
            for l in range(-ylmin, ylmax+1):
                for m in range(Nr+1):
                    for n in range(len(thetamnv[m])):
                        xi=1
                        if m==0 or m==Nr:
                            xi=1/2
                        Ntheta = len(thetamnv[m])
                        r = rmv[m]
                        theta = thetamnv[m][n]
                        wy[k+ykmin,l+ylmin] += hr*r*self.G(r)*2*np.pi/Ntheta*np.sin(theta)*xi*self.Phi2(-l+1/2+r*np.cos(theta)/h)*self.Phi2(-k+1+r*np.sin(theta)/h)

    elif method=='scipy':
        # need to be careful with the integration domain here (we do the integral in r, theta but the function Phi is non zero on a square)
        for k in range(-xkmin, xkmax+1):
            for l in range(-xlmin, xlmax+1):
                # the corners of the square on which the Phi is nonzero
                if phiN==1:
                    x_c = np.array([(l-1)*h, (l-1)*h, l*h, l*h])
                    y_c = np.array([(k-1/2)*h, (k+1/2)*h, (k-1/2)*h, (k+1/2)*h])
                else: # bigger square
                    x_c = np.array([(l-3/2)*h, (l-3/2)*h, (l+1/2)*h, (l+1/2)*h])
                    y_c = np.array([(k-1)*h, (k+1)*h, (k-1)*h, (k+1)*h])
                # we take the integration domain as the segment of the disk that contains this square
                rr = np.sqrt(x_c**2 + y_c**2)
                thth = np.arctan2(y_c, x_c)

                if np.any(y_c>=0) and np.any(y_c<=0) and np.any(x_c<0):
                    thth[thth<0]+=2*np.pi # shift because atan2 returns in [-pi,pi]

                thmin = np.min(thth)
                thmax = np.max(thth)
                rmin = np.min(rr)
                rmax = np.max(rr)
                
                #### check if the origin is in the square
                if x_c[0]*x_c[2] <=0 and y_c[0]*y_c[1] <=0:
                    rmin=0
                    thmin=0
                    thmax=2*np.pi
                    
                # also the maximal radius is R
                rmax = np.min([R,rmax])

                def f_to_integrate(r,theta):
                    return self.G(r)*r*np.cos(theta)*Phi(-l+1+np.cos(theta)*r/h)*Phi(-k+0.5+r*np.sin(theta)/h)
                wx[k+xkmin,l+xlmin] = dblquad(f_to_integrate,thmin,thmax,rmin,rmax, epsabs=int_tol)[0] # use scipy's quadrature

        ###########
        ### The y -components
        for k in range(-ykmin, ykmax+1):
            for l in range(-ylmin, ylmax+1):
                # the corners of the square on which the Phi is nonzero
                if phiN==1:
                    x_c = np.array([(l-1/2)*h, (l-1/2)*h, (l+1/2)*h, (l+1/2)*h])
                    y_c = np.array([(k-1)*h, k*h, (k-1)*h, k*h])
                else:
                    x_c = np.array([(l-1)*h, (l-1)*h, (l+1)*h, (l+1)*h])
                    y_c = np.array([(k-3/2)*h, (k+1/2)*h, (k-3/2)*h, (k+1/2)*h])
                # we take the integration domain as the segment of the disk that contains this square
                rr = np.sqrt(x_c**2 + y_c**2)
                thth = np.arctan2(y_c, x_c)

                if np.any(y_c>=0) and np.any(y_c<=0) and np.any(x_c<0):
                    thth[thth<0]+=2*np.pi # shift because atan2 returns in [-pi,pi]

                thmin = np.min(thth)
                thmax = np.max(thth)
                rmin = np.min(rr)
                rmax = np.max(rr)
                
                #### check if the origin is in the square
                if x_c[0]*x_c[2] <=0 and y_c[0]*y_c[1] <=0:
                    rmin=0
                    thmin=0
                    thmax=2*np.pi
                    
                # also the maximal radius is R
                rmax = np.min([R,rmax])
                
                def f_to_integrate(r,theta):
                    return self.G(r)*r*np.sin(theta)*Phi(-l+1/2+np.cos(theta)*r/h)*Phi(-k+1+r*np.sin(theta)/h)
                wy[k+ykmin,l+ylmin] = dblquad(f_to_integrate,thmin,thmax,rmin,rmax, epsabs=int_tol)[0] # use scipy's quadrature

    ## also compute the matrices V that will be used for computing the FFTs
    # follow Gerisch 2010 here
    Vx = np.zeros((N,N))
    Vx[:xkmax+1,:xlmax+1] = wx[xkmin:,xlmin:]
    Vx[-xkmin:,:xlmax+1] = wx[:xkmin,xlmin:]
    Vx[:xkmax+1,-xlmin:] = wx[xkmin:,:xlmin]
    Vx[-xkmin:,-xlmin:] = wx[:xkmin,:xlmin]
    Vx[1:,:] = Vx[-1:0:-1,:]
    Vx[:,1:] = Vx[:,-1:0:-1]
    
    Vy = np.zeros((N,N))
    Vy[:ykmax+1,:ylmax+1] = wy[ykmin:,ylmin:]
    Vy[-ykmin:,:ylmax+1] = wy[:ykmin,ylmin:]
    Vy[:ykmax+1,-ylmin:] = wy[ykmin:,:ylmin]
    Vy[-ykmin:,-ylmin:] = wy[:ykmin,:ylmin]
    Vy[1:,:] = Vy[-1:0:-1,:]
    Vy[:,1:] = Vy[:,-1:0:-1]
    
    return wx, wy, Vx, Vy, xkl, ykl



def phi_K(r, delta=2):
    """ Koren limiter function """
    t1 = np.min([2*r, delta*np.ones_like(r), 1/3 + 2/3*r], axis=0)
    return np.max([t1, np.zeros_like(r)], axis=0)
def phi_VL(r):
    """ Van Leer limiter function """
    return (r + abs(r))/(1+abs(r))


#########################################################
##################### One dimension
#########################################################

class Solver1DPeriodic(object):
    """ One population, periodic boundary conditions, linear packing function with carrying capacity K and constant diffusion constant
    Ie solve sthe equation u_t = -d_x ( -D u_x + chi0 p(u) u a)
    where a is the integral for the cell-cell interactions. 
    """
    def __init__(self, **params):
        self.D = params['D']
        self.K = params['K']
        self.g = params['g'] # the interaction function (scaled), vectorized
        self.chi0 = params['chi0']
        self.sigma = params['sigma']
        def G_vec(x):
            return np.sign(x) * self.g(abs(x)/self.sigma)/self.sigma
        self.G_vec = G_vec
        self.p = lambda x: 1- x/self.K
        if 'd' in params.keys(): # pressure component
            self.d=params['d']
        else:
            self.d = 0
        
    def prepsolve(self, L, N, R, phiN=2):
        ## determine the weight vector
        self.w, self.Vcol, self.lminmax = get_kernelweights_1d(self.G_vec, L, N, R, phiN)
        self.L = L
        self.N = N
        self.R = R
    
    def solve(self, T, dt, u0, save_every=1, method='scipy'):
        """
        finite volume with computation of the integrals using FFTs (as in Gerisch 2010).
        The weight vector has to be predetermined using the prepsolve function.
        Timestepping is determined by 'method' argument; either standard forward euler, or if method is 'scipy', then use solve_ivp.
        Don't need to save at every time step. 
        """
        
        h = self.L/self.N
        xx = np.linspace(0, self.L, self.N, endpoint=0) # no endpoint (periodicity)
        
        Nsteps = int(T/dt)
        Nsave = Nsteps//save_every

        uu = np.zeros((Nsave, self.N)) # for keeping the results
        uu[0,:] = u0
        
        if method=='fwdeuler':  
            u = u0
            for i in range(1,Nsteps):
                # diffusive flux at half-points
                Fdiff = -self.D*(np.roll(u,-1) - u)/h
                # advective flux at half points, compute using the FFT
                uhalf = (np.roll(u, -1) + u)/2
                a = ifft(fft(self.Vcol)*fft(u)).real
                Fadv = a*uhalf*self.p(uhalf)*self.chi0
                ## pressure
                Fpr = -self.d*uhalf*(np.roll(u,-1) - u)/h
                ### Update
                u += dt/h*(-Fdiff + np.roll(Fdiff, 1) - Fadv + np.roll(Fadv, 1) - Fpr + np.roll(Fpr, 1))
                if i%save_every==0:
                    uu[i//save_every,:] = u
        elif method[:5]=='scipy':
            if len(method)>5: # the solver is also given (for example scipyBDF, scipyRK45,...)
                integration_method = method[5:]
            else:
                integration_method='RK45'
            # use solve_ivp
            def dudt(t,u):
                Fdiff = -self.D*(np.roll(u,-1) - u)/h
                # advective flux at half points, compute using the FFT
                uhalf = (np.roll(u, -1) + u)/2
                a = ifft(fft(self.Vcol)*fft(u)).real
                Fadv = a*uhalf*self.p(uhalf)*self.chi0
                
                return 1/h*(-Fdiff + np.roll(Fdiff, 1) - Fadv + np.roll(Fadv, 1))
            
            sol = solve_ivp(dudt, (0, T), t_eval = np.linspace(0, T, Nsave), y0=u0, method=integration_method)
            self.sol = sol # keep for inspection later possibly
            for i in range(sol.y.shape[1]):
                uu[i,:] = sol.y[:,i]
            
        self.xx = xx
        self.uu = uu
        self.tt = np.linspace(0, T, uu.shape[0])

class Solver1DBoundary(object):
    """ One population, with boundary conditions, linear packing function with carrying capacity K and constant diffusion constant.
    NEW nov 2024: we added the nonlinear diffusion with parameter epsilon to model population pressure as in carillo et al 2019
    The equation u_t = -d_x ( -(D+epsilon*u) u_x + up(u) * (a + b))
    where a is the integral for the cell-cell interactions and b is another integral that indicates interaction with the boundary.
    Boundary is represented by a 'field' of boundary material v which is zero inside the domain and 1 outside. 
    There is a separate interaction function Gb for the boundary with its own range and strength. 
    NEW january 2025, implementation of upwinding etc. for advection terms. Also added option to give a reaction term
    NEW february, allow asymmetry in the boundary effect

    """
    def __init__(self, **params):
        self.D = params['D']
        self.K = params['K']
        self.g = params['g'] # the interaction function (scaled), vectorized
        self.chi0 = params['chi0']
        self.sigma = params['sigma']
        if 'epsilon' not in params.keys(): # for backwards compatibility
            self.epsilon=0
        else:
            self.epsilon = params['epsilon']
        if 'reaction_term' not in params.keys():
            self.reaction_term = lambda u: 0
        else:
            self.reaction_term = params['reaction_term']
        if 'Drho' in params.keys():
            ##### to make diffusion density dependent
            #### this is a function
            self.Drho = params['Drho']
        else:
            self.Drho = lambda rho: 0

        def G_vec(x):
            return np.sign(x) * self.g(abs(x)/self.sigma)/self.sigma
        self.G_vec = G_vec
        self.p = lambda x: 1- x/self.K
        
        # boundary things
        self.chib=params['chib']

        ## boundary asymmetry: boundary on one side is multiplied by 1 + boundary_asymmetry
        if 'boundary_asymmetry' in params.keys():
            self.boundary_asymmetry = params['boundary_asymmetry']
        else:
            self.boundary_asymmetry = 0.

        self.gb = params['gb'] # interaction function with boundary
        self.sigmab = params['sigmab'] # interaction length scale with boundary
        
        def Gb_vec(x):
            return np.sign(x)*self.gb(abs(x)/self.sigmab)/self.sigmab
        self.Gb_vec = Gb_vec
        
    def prepsolve(self, L, N, R, Rb, phiN=2, correct=False):
        ## determine the weight vectors. 
        # We have w and wb, where wb is for the boundary interaction. 
        # note, L is the actual domain size. We also define an extended domain size (basically L + 2R) 
        # for the convolution
        # if correct is True, use correct boundaries and centers for the finite volume discretization.
        # if False, it is N points including 0 and L but this means that the boundaries are at -h/2 and L+h/2
        
        h = L/(N-1)
        if correct:
            h=L/N
        extra_space = np.max([R, Rb])
        Nb = int(extra_space/h)+1 # boundary points added on the left, we will add one less on the right (no endpoint- periodicity)
        # update extra_space to that we get exactly the right discretization
        extra_space = Nb*h
        
        self.w, self.Vcol, self.lminmax = get_kernelweights_1d(self.G_vec, L+2*extra_space, N+Nb+Nb-1, R, phiN)
        
        # also for the boundary
        self.wb, self.Vcolb, self.lminmaxb = get_kernelweights_1d(self.Gb_vec, L+2*extra_space, N+Nb+Nb-1, Rb, phiN)
        
        self.L = L
        self.N = N
        self.Nb = Nb
        self.R = R
        self.Rb = Rb
        
        self.extra_space = extra_space
        self.h=h
        
        xx = np.linspace(0, self.L, self.N, endpoint=1)
        xx_e = np.linspace(-self.extra_space, self.L + self.extra_space, self.N + 2*Nb-1, endpoint=0) # extended domain
        if correct:
            xx = np.linspace(h/2, self.L-h/2, self.N, endpoint=1)
            xx_e = np.linspace(-self.extra_space+h/2, self.L + self.extra_space-h/2, self.N + 2*Nb-1, endpoint=0) # extended domain
            
        # compute the function which will denote the boundary interactions.
        # i.e. the nonlocal part but with the boundary field
        # the boundary field: 1 outside of domain, zero inside
        v = np.ones_like(xx_e)
        v[Nb:-Nb+1] = 0
        self.v=v
        self.a_boundary = ifft(fft(self.Vcolb)*fft(v)).real

        ##### multiply the boundary 'velocity field' by the asymmetry
        ## linear gradient
        self.a_boundary = self.a_boundary * (1+ self.boundary_asymmetry/self.L*xx_e)
        
        self.xx=xx
        self.xxe=xx_e
        
    def solve(self, T, dt, u0, save_every=1, upwinding=False, method='scipy', extra_args={}):
        """
        finite volume with computation of the integrals using FFTs (as in Gerisch 2010).
        The weight vector has to be predetermined using the prepsolve function.
        Timestepping is determined by 'method' argument; either standard forward euler, or if method is 'scipy', then use solve_ivp. extra_args can be a dictionary and it is passed as keywords to solve_ivp
        Don't need to save at every time step. 
        
        Special here: boundary conditions need to be enforced.
        """
        Nb = self.Nb # for ease of notation
        h = self.h
        
        Nsteps = int(T/dt)
        Nsave = Nsteps//save_every

        uu = np.zeros((Nsave, self.N)) # for keeping the results
        uu[0,:] = u0
        
        ## we will simulate using the extended domain, but save only the actual domain
        u0e = np.zeros(self.N + 2*self.Nb-1)
        u0e[Nb:-Nb+1] = u0
        self.u0e = u0e

        ### definition of the right-hand side
        def dudt(t,u):
            uhalf = (np.roll(u, -1) + u)/2

            # diffusive flux at half-points
            Fdiff = -(self.D+self.epsilon*uhalf + self.Drho(uhalf))*(np.roll(u,-1) - u)/h

            # velocity due to cell-cell interactions at half points, compute using the FFT            
            a = ifft(fft(self.Vcol)*fft(u))

            ## advective flux
            if upwinding:
                total_a = self.p(uhalf) *( a*self.chi0 + self.a_boundary*self.chib) # velocity vector, all contributions
                r = (np.roll(u,-1) - u)/(u- np.roll(u,1)) #smoothness function evaluated at half points
                if 0: ## testing
                    S_plus = u + 0.5* phi_K(r)*(u - np.roll(u,1))
                    S_plus[u==np.roll(u,1)] = u[u==np.roll(u,1)]
                    S_min = np.roll(u,-1) + 0.5*phi_K(1/np.roll(r,-1))*(np.roll(u, -1) - np.roll(u, -2))
                    S_min[np.roll(u, -1) == np.roll(u, -2)]=np.roll(u,-1)[np.roll(u, -1) == np.roll(u, -2)]
                else:
                    S_plus = u
                    S_min = np.roll(u,-1)
                Fadv = np.maximum(0,total_a)*S_plus + np.minimum(0, total_a)*S_min
            else:
                # old behavior, use central differences
                Fadv = uhalf*self.p(uhalf)*(a*self.chi0 + self.a_boundary*self.chib)
            
            ### compensate for the boundary adhesion such that total flux across boundary is zero on both sides
            Fdiff[Nb-1] = -Fadv[Nb-1]
            Fdiff[-Nb] = -Fadv[-Nb]
            
            return 1/h*(-Fdiff + np.roll(Fdiff, 1) - Fadv + np.roll(Fadv, 1)) + self.reaction_term(u)*(1-self.v) #### Reaction term not on the outside! These values should stay zero
        
        if method=='fwdeuler':
            u=u0e.copy()
            dt = self.T/Nsteps
            for i in range(1,Nsteps):
                ### Update
                u += dt *dudt(u,i*dt)

                if i%save_every==0:
                    uu[i//save_every,:] = u[Nb:-Nb+1]
                    
        elif method[:5]=='scipy':
            if len(method)>5: # the solver is also given (for example scipyBDF, scipyRK45,...)
                integration_method = method[5:]
            else:
                integration_method='RK45'
            sol = solve_ivp(dudt, (0, T), t_eval = np.linspace(0, T, Nsave), y0=u0e, method=integration_method, **extra_args)
            self.sol = sol # keep for inspection later possibly
            for i in range(sol.y.shape[1]):
                uu[i,:] = sol.y[Nb:-Nb+1,i]

        self.uu = uu
        self.tt = np.linspace(0, T, uu.shape[0])
        
####################################
################### Two dimensions
####################################

class Solver2DPeriodic(object):
    """ One population, periodic boundary conditions, linear packing function with carrying capacity K and constant diffusion constant
    Ie solve sthe equation u_t = -d_x ( -D u_x + chi0 p(u) u a)
    where a is the integral for the cell-cell interactions. 
    
    Two dimensions (square). 
    """
    def __init__(self, **params):
        self.D = params['D']
        self.K = params['K']
        self.g = params['g'] # the interaction function (scaled), vectorized
        self.chi0 = params['chi0']
        self.sigma = params['sigma']
        def G(x):
            # x only positive (distance) - this is different form the 1D case
            # also note the different normalization
            return self.g(x/self.sigma)/self.sigma**2
        self.G = G
        self.p = lambda x: 1- x/self.K
        
    def prepsolve(self, L, N, R, phiN = 2, method='scipy', int_tol=1e-2, Nr=50):
        """ this function sets some of the matrices we need for solving the system.
        The function to compute all of this is defined outside the class.        
        """
        self.L = L
        self.N = N
        self.R = R
        h = L/N
        self.h = h
        
        wx,wy,Vx,Vy,xkl,ykl = get_kernelweights_2d(self.G, L, N, R, phiN, method='gerisch', int_tol=1e-2, Nr=50)
        self.wx = wx
        self.wy = wy
        self.Vx = Vx
        self.Vy = Vy
        self.xkmin, self.xkmax, self.xlmin, self.xlmax = xkl
        self.ykmin, self.ykmax, self.ylmin, self.ylmax = ykl

    
    def solve(self, T, dt, u0, save_every=1, upwinding=False, method='scipy'):
        """
        finite volume method, with computation of the integrals using FFTs (as in Gerisch 2010)
        nonlocal terms evaluated using FFT.
        Do not save the output at every timepoint necessarily (save_every)
        For timestepping can give argument 'scipy' to use solve_ivp and 'fwdeuler' for basic forward euler
        """
        
        # x and y are not needed in the computation but we'll save them
        xx = np.linspace(0,self.L,self.N,endpoint=0)
        yy = np.linspace(0,self.L,self.N,endpoint=0)
        
        Nsteps = int(T/dt)
        Nsave = Nsteps//save_every
        uu_out = np.zeros((Nsave, self.N,self.N)) # for keeping the results. first axis is time

        def dudt(t,u):
            # u is vector
            u = u.reshape((self.N, self.N))
            # diffusive flux at half-points
            Fdiff_x = -self.D*(np.roll(u,-1, axis=1) - u)/self.h
            Fdiff_y = -self.D*(np.roll(u, -1, axis=0) - u)/self.h
            
            # advective flux at half points, compute using the FFT
            uhalf_x = (np.roll(u, -1, axis=1) + u)/2
            uhalf_y = (np.roll(u, -1, axis=0) + u)/2
            # evaluate the nonlocal terms
            a_x = ifft2(fft2(self.Vx)*fft2(u))
            a_y = ifft2(fft2(self.Vy)*fft2(u))
            
            if upwinding:
                v_x = self.p(uhalf_x) * a_x*self.chi0
                v_y = self.p(uhalf_y) * a_y*self.chi0 
                #smoothness function evaluated at half points
                r_x = (np.roll(u,-1, axis=1) - u)/(u- np.roll(u,1, axis=1))
                r_y = (np.roll(u,-1, axis=0) - u)/(u- np.roll(u,1, axis=0)) 
                if 1: ## testing
                    Sp_x = u + 0.5* phi_K(r_x)*(u - np.roll(u,1, axis=1))
                    Sp_x[u==np.roll(u,1, axis=1)] = u[u==np.roll(u,1, axis=1)]
                    Sm_x = np.roll(u,-1, axis=1) + 0.5*phi_K(1/np.roll(r_x,-1, axis=1))*(np.roll(u, -1, axis=1) - np.roll(u, -2, axis=1))
                    Sm_x[np.roll(u, -1, axis=1) == np.roll(u, -2, axis=1)]=np.roll(u,-1, axis=1)[np.roll(u, -1, axis=1) == np.roll(u, -2, axis=1)]

                    Sp_y = u + 0.5* phi_K(r_y)*(u - np.roll(u,1, axis=0))
                    Sp_y[u==np.roll(u,1, axis=0)] = u[u==np.roll(u,1, axis=0)]
                    Sm_y = np.roll(u,-1, axis=0) + 0.5*phi_K(1/np.roll(r_y,-1, axis=0))*(np.roll(u, -1, axis=0) - np.roll(u, -2, axis=0))
                    Sm_y[np.roll(u, -1, axis=0) == np.roll(u, -2, axis=0)]=np.roll(u,-1, axis=0)[np.roll(u, -1, axis=0) == np.roll(u, -2, axis=0)]
                else:
                    Sp_x = u
                    Sp_y = u
                    Sm_x = np.roll(u,-1, axis=1)
                    Sm_y = np.roll(u,-1, axis=0)
                Fadv_x = np.maximum(0,v_x)*Sp_x + np.minimum(0, v_x)*Sm_x
                Fadv_y = np.maximum(0,v_y)*Sp_y + np.minimum(0, v_y)*Sm_y
            else:
                # old behavior, use central differences
                Fadv_x = a_x*uhalf_x*self.p(uhalf_x)*self.chi0
                Fadv_y = a_y*uhalf_y*self.p(uhalf_y)*self.chi0
            return 1/self.h*(-Fdiff_x + np.roll(Fdiff_x, 1, axis=1) - Fdiff_y + np.roll(Fdiff_y,1, axis=0) - Fadv_x + np.roll(Fadv_x, 1, axis=1) - Fadv_y + np.roll(Fadv_y, 1, axis=0)).flatten()
        
        
        if method=='fwdeuler':
            uu_out[0,:,:] = u0
            u = u0 
            for i in range(1,Nsteps):
                
                
                ### Update using fwd Euler. 
                u = u + dt* dudt(u.flatten())

                if i % save_every == 0:
                    uu_out[i//save_every,:,:]=u
        elif method[:5]=='scipy':
            if len(method)>5: # the solver is also given (for example scipyBDF, scipyRK45,...)
                    integration_method = method[5:]
            else:
                integration_method='RK45'
            
            sol = solve_ivp(dudt, (0, T), t_eval = np.linspace(0, T, Nsave), y0=u0.flatten(), method=integration_method)
            self.sol = sol # keep for inspection later possibly
            for i in range(sol.y.shape[1]):
                uu_out[i,:,:] = sol.y[:,i].reshape((self.N, self.N))
        else:
            print('method {} not implemented'.format(method))
       
        self.xx = xx
        self.yy = yy
        self.uu = uu_out
        self.tt = np.linspace(0,T,uu_out.shape[0])
        
        
class Solver2DBoundary(object):
    """Two dimensional system with a boundary. We embed the domain into a square and use the periodic solver. 
    We include interaction of the cells with a 'boundary material'
    """
    def __init__(self, **params):
        self.D = params['D']
        self.K = params['K']
        self.g = params['g'] # the interaction function (scaled), vectorized
        self.chi0 = params['chi0']
        self.sigma = params['sigma']
        def G(x):
            return self.g(abs(x)/self.sigma)/self.sigma**2
        self.G = G
        self.p = lambda x: 1- x/self.K
        
        # boundary things
        self.chib=params['chib']
        self.gb = params['gb'] # interaction function with boundary
        self.sigmab = params['sigmab'] # interaction length scale with boundary

        ##### NEW density-dependent diffusion
        if 'Drho' in params.keys():
            self.Drho = params['Drho']
        else:
            self.Drho = lambda u: 0

        ### NEW option, a reaction term
        if 'F' in params:
            self.F = params['F'] #### a function
        else:
            self.F = lambda x: 0*x
        
        def Gb(x):
            return self.gb(abs(x)/self.sigmab)/self.sigmab**2
        self.Gb = Gb
        
        
    def prepsolve(self, domain_f, L, N, R, Rb, phiN = 2, method='gerisch', int_tol=1e-2, Nr=50):
        """ this function sets some of the matrices we need for solving the system (computing the nonlocal term)
        The function to compute these matrices is defined outside the class.
        Here, we also define the domain. the domain is defined as a function of x and y, which should be 1 inside the domain and zero outside the domain.
        L is the size of the box in which the domain is embedded. You need to already take care that this is large enough:
        there should be a buffer distance of at least R from the domain to the boundary of the square. 
        """
        self.L = L
        self.N = N
        self.R = R
        h = L/N
        self.h = h
        
        ### define a mask for the domain
        xx = np.linspace(0, L, N, endpoint=0)
        yy = np.linspace(0, L, N, endpoint=0)
        
        xxx, yyy = np.meshgrid(xx, yy)
        
        
        domain_mask = domain_f(xxx,yyy)
        self.xxx = xxx
        self.yyy=yyy
        self.domain_mask = domain_mask
        
        wx,wy,Vx,Vy,xkl,ykl = get_kernelweights_2d(self.G, L, N, R, phiN, method, int_tol, Nr)
        self.wx = wx
        self.wy = wy
        self.Vx = Vx
        self.Vy = Vy
        self.xkmin, self.xkmax, self.xlmin, self.xlmax = xkl
        self.ykmin, self.ykmax, self.ylmin, self.ylmax = ykl
        
        # same thing for the boundary
        wxb,wyb,Vxb,Vyb,xklb,yklb = get_kernelweights_2d(self.Gb, L, N, Rb, phiN, method, int_tol, Nr)
        self.wxb = wxb
        self.wyb = wyb
        self.Vxb = Vxb
        self.Vyb = Vyb
        self.xkminb, self.xkmaxb, self.xlminb, self.xlmax = xklb
        self.ykminb, self.ykmaxb, self.ylminb, self.ylmax = yklb
        
    def solve(self, T, dt, u0, save_every=1, upwinding=False, method='scipy'):
        """
        finite volume method, with computation of the integrals using FFTs (as in Gerisch 2010)
        nonlocal terms evaluated using FFT.
        Do not save the output at every timepoint necessarily (save_every)
        For timestepping can give argument 'scipy' to use solve_ivp and 'fwdeuler' for basic forward euler
        """
        # compute the function which will denote the boundary interactions.
        # i.e. the nonlocal part but with the boundary field
        # the boundary field: 1 outside of domain, zero inside
        v = np.zeros_like(self.xxx)
        v[~self.domain_mask] = 1
        self.v=v
        
        a_boundary_x = ifft2(fft2(self.Vxb)*fft2(v)).real
        a_boundary_y = ifft2(fft2(self.Vyb)*fft2(v)).real
        self.a_boundary_x = a_boundary_x
        self.a_boundary_y = a_boundary_y
        
        ##### Find the indices of the points where a zero-flux condition needs to be enforced.
        y_b_up=(~np.roll(self.domain_mask, -1, axis=0) & self.domain_mask) # this is a mask, it is equal to 1 for pixels where the pixel is in the domain but the pixel 1 above is not. On these pixels the y flux should be zero
        y_b_down=(np.roll(self.domain_mask, -1, axis=0) & ~self.domain_mask) # here the flux up should also be zero
        x_b_right=(~np.roll(self.domain_mask, -1, axis=1) & self.domain_mask) # pixel in domain, but pixel to the right is not. x=flux at this index should be zero
        x_b_left=(np.roll(self.domain_mask, -1, axis=1) & ~self.domain_mask)
        
        # save for possible inspection
        self.y_b_up = y_b_up
        self.y_b_down = y_b_down
        self.x_b_right = x_b_right
        self.x_b_left = x_b_left
        
        Nsteps = int(T/dt)
        Nsave = Nsteps//save_every
        uu_out = np.zeros((Nsave, self.N,self.N)) # for keeping the results. first axis is time. Note: unlike in 1d we keep the full square

        ### definition of the ODE system after spatial discretization
        def dudt(t,u):
            # takes as a vector for compatibility with scipy
            u = u.reshape((self.N, self.N))

            
            
            uhalf_x = (np.roll(u, -1, axis=1) + u)/2
            uhalf_y = (np.roll(u, -1, axis=0) + u)/2

            # diffusive flux at half-points
            Fdiff_x = -(self.D + self.Drho(uhalf_x))*(np.roll(u,-1, axis=1) - u)/self.h
            Fdiff_y = -(self.D + self.Drho(uhalf_y))*(np.roll(u, -1, axis=0) - u)/self.h


            # advective flux at half points, compute using the FFT

            # evaluate the nonlocal terms
            a_x = ifft2(fft2(self.Vx)*fft2(u))
            a_y = ifft2(fft2(self.Vy)*fft2(u))

            if upwinding:
                v_x = self.p(uhalf_x) * (self.chi0*a_x + self.chib*a_boundary_x)
                v_y = self.p(uhalf_y) * (self.chi0*a_y + self.chib*a_boundary_y)
                #smoothness function evaluated at half points
                r_x = (np.roll(u,-1, axis=1) - u)/(u- np.roll(u,1, axis=1))
                r_y = (np.roll(u,-1, axis=0) - u)/(u- np.roll(u,1, axis=0)) 
                if 1: ## testing
                    Sp_x = u + 0.5* phi_K(r_x)*(u - np.roll(u,1, axis=1))
                    Sp_x[u==np.roll(u,1, axis=1)] = u[u==np.roll(u,1, axis=1)]
                    Sm_x = np.roll(u,-1, axis=1) + 0.5*phi_K(1/np.roll(r_x,-1, axis=1))*(np.roll(u, -1, axis=1) - np.roll(u, -2, axis=1))
                    Sm_x[np.roll(u, -1, axis=1) == np.roll(u, -2, axis=1)]=np.roll(u,-1, axis=1)[np.roll(u, -1, axis=1) == np.roll(u, -2, axis=1)]

                    Sp_y = u + 0.5* phi_K(r_y)*(u - np.roll(u,1, axis=0))
                    Sp_y[u==np.roll(u,1, axis=0)] = u[u==np.roll(u,1, axis=0)]
                    Sm_y = np.roll(u,-1, axis=0) + 0.5*phi_K(1/np.roll(r_y,-1, axis=0))*(np.roll(u, -1, axis=0) - np.roll(u, -2, axis=0))
                    Sm_y[np.roll(u, -1, axis=0) == np.roll(u, -2, axis=0)]=np.roll(u,-1, axis=0)[np.roll(u, -1, axis=0) == np.roll(u, -2, axis=0)]
                else:
                    Sp_x = u
                    Sp_y = u
                    Sm_x = np.roll(u,-1, axis=1)
                    Sm_y = np.roll(u,-1, axis=0)
                Fadv_x = np.maximum(0,v_x)*Sp_x + np.minimum(0, v_x)*Sm_x
                Fadv_y = np.maximum(0,v_y)*Sp_y + np.minimum(0, v_y)*Sm_y
            else:
                # old behavior, use central differences
                Fadv_x = uhalf_x*self.p(uhalf_x)*(self.chi0*a_x + self.chib*a_boundary_x)
                Fadv_y = uhalf_y*self.p(uhalf_y)*(self.chi0*a_y + self.chib*a_boundary_y)
                
            ## impose the zero flux boundary conditions
            Fadv_x[x_b_right] = -Fdiff_x[x_b_right]
            Fadv_x[x_b_left] = -Fdiff_x[x_b_left]
            Fadv_y[y_b_up] = -Fdiff_y[y_b_up]
            Fadv_y[y_b_down] = -Fdiff_y[y_b_down]

            return 1/self.h*(-Fdiff_x + np.roll(Fdiff_x, 1, axis=1) - Fdiff_y + np.roll(Fdiff_y,1, axis=0) - Fadv_x + np.roll(Fadv_x, 1, axis=1) - Fadv_y + np.roll(Fadv_y, 1, axis=0)).flatten() + self.F(u.flatten())
            

        if method=='fwdeuler':
            uu_out[0,:,:] = u0
            u = u0 
            for i in range(1,Nsteps):
                
                ### Update using fwd Euler. 
                u = u + dt * dudt(u.flatten())
                
                if i % save_every == 0:
                    uu_out[i//save_every,:,:]=u
        elif method[:5]=='scipy':
            if len(method)>5: # the solver is also given (for example scipyBDF, scipyRK45,...)
                integration_method = method[5:]
            else:
                integration_method='RK45'
                        
            sol = solve_ivp(dudt, (0, T), t_eval = np.linspace(0, T, Nsave), y0=u0.flatten(), method=integration_method)
            self.sol = sol # keep for inspection later possibly
            for i in range(sol.y.shape[1]):
                uu_out[i,:,:] = sol.y[:,i].reshape((self.N, self.N))
        else:
            print('method {} not implemented'.format(method))
       
        self.uu = uu_out
        self.tt = np.linspace(0,T,uu_out.shape[0])
