import numpy as np
from math import comb

# This is based on the paper's SIR example

class SIR:
    def __init__(self, mu_I, r, lambda_q, N, delta_t, scale=1):
        # parameter for rho in p_R
        self.mu_I = mu_I  

        # parameter for q
        self.lambda_q = lambda_q

        # probability that a susceptible person becomes infected upon contact with an infectious individual.
        # assumed to be constant
        self.r = r 
        self.N = N # total population
        self.delta_t = delta_t
        self.scale = scale # doesn't do anything currently

        # state is (X_S, X_I), where X_S + X_I <= N
        self.state_space = []
        for i in range(self.N+1):
            for j in range(self.N-i+1):
                self.state_space.append((i,j))

    def beta(self, X_I):
        # probability that the next interaction of a random susceptible person is with an infectious person.
        # assumed to be uniform 
        return (X_I)/self.N

    def q(self, X_I):
        # overall probability that a susceptible person becomes infected
        return 1-np.exp(-1*self.lambda_q**self.delta_t*self.beta(X_I)*self.r)

    def p_I(self, i, X_S, X_I):
        # probability of i people becoming infected in the next time step given X_S and X_I
        if X_S == self.N or X_I == 0:
            if i == 0:
                return 1
            return 0
        
        q = self.q(X_I)
        if i >= 0 and i <= X_S:
            return comb(X_S, i) * q**i * (1-q)**(X_S - i)
        return 0

    def p_R(self, r, X_S, X_I):
        # probability that r people become removed given X_S and X_I

        if X_I == 0:
            if r == 0:
                return 1
            return 0

        # rho := probability an infected recovers by the next time step
        rho = 1-np.exp(-1*self.mu_I*self.delta_t)
        if r >= 0 and r <= X_I:
            return comb(X_I, r)*rho**r*(1-rho)**(X_I-r)
        return 0

    def p(self, X_S, X_I, x_S, x_I):
        # transition probability starting from (X_S,X_I) and moving to (x_s, x_i)
        if x_S >= 0 and x_S <= X_S and (x_S+x_I) >= X_S and (x_S+x_I) <= (X_S+X_I):
            return self.p_I(X_S-x_S, X_S, X_I)*self.p_R(X_S+X_I-x_S-x_I, X_S, X_I)
        return 0

    def p_matrix(self):
        n = len(self.state_space)
        P = np.zeros((n,n))
        for i, (X_S, X_I) in enumerate(self.state_space):
            for j, (x_S, x_I) in enumerate(self.state_space):
                P[i,j] = self.p(X_S,X_I,x_S,x_I)
        return P

    


    



