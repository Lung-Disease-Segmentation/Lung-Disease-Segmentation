import numpy as np
import time


def levy_flight(dim):
    beta = 1.5
    sigma = (np.math.gamma(1 + beta) * np.sin(np.pi * beta / 2) / (
                np.math.gamma((1 + beta) / 2) * beta * 2 ** ((beta - 1) / 2))) ** (1 / beta)
    u = np.random.randn(dim) * sigma
    v = np.random.randn(dim)
    step = u / np.abs(v) ** (1 / beta)
    return step


def SBOA(X, fitness, lb, ub, T):
    N, dim = X.shape
    lb = np.ones(dim) * lb
    ub = np.ones(dim) * ub

    # Initialization
    # X = lb + np.random.rand(N, dim) * (ub - lb)
    fit = np.array([fitness(X[i, :]) for i in range(N)])

    # Main loop
    best_score = None
    best_pos = None
    SBOA_curve = np.zeros(T)
    ct = time.time()
    for t in range(T):
        CF = (1 - t / T) ** (2 * t / T)

        # Update the global best
        best_idx = np.argmin(fit)
        if t == 0 or fit[best_idx] < best_score:
            best_score = fit[best_idx]
            best_pos = X[best_idx, :].copy()

        # The secretary bird's predation strategy
        for i in range(N):
            if t < T / 3:  # Secretary bird search prey stage
                X_random_1, X_random_2 = X[np.random.choice(N, 2, replace=False)]
                R1 = np.random.rand(dim)
                X1 = X[i, :] + (X_random_1 - X_random_2) * R1
                X1 = np.clip(X1, lb, ub)
            elif T / 3 <= t < 2 * T / 3:  # Secretary bird approaching prey stage
                RB = np.random.randn(dim)
                X1 = best_pos + np.exp((t / T) ** 4) * (RB - 0.5) * (best_pos - X[i, :])
                X1 = np.clip(X1, lb, ub)
            else:  # Secretary bird attacks prey stage
                RL = 0.5 * levy_flight(dim)
                X1 = best_pos + CF * X[i, :] * RL
                X1 = np.clip(X1, lb, ub)

            f_newP1 = fitness(X1)
            if f_newP1[i] <= fit[i]:
                X[i, :] = X1[i]
                fit[i] = f_newP1[i]

        # Secretary Bird's escape strategy
        r = np.random.rand()
        k = np.random.randint(N)
        X_random = X[k, :]

        for i in range(N):
            if r < 0.5:
                RB = np.random.rand(dim)
                X2 = best_pos + (1 - t / T) ** 2 * (2 * RB - 1) * X[i, :]
                X2 = np.clip(X2, lb, ub)
            else:
                K = round(1 + np.random.rand())
                R2 = np.random.rand(dim)
                X2 = X[i, :] + R2 * (X_random - K * X[i, :])
                X2 = np.clip(X2, lb, ub)

            f_newP2 = fitness(X2)
            if f_newP2[i] <= fit[i]:
                X[i, :] = X2[i]
                fit[i] = f_newP2[i]

        SBOA_curve[t] = best_score
    CT = time.time() - ct
    return best_score, SBOA_curve, best_pos, CT


if __name__ == '__main__':

    # Example of usage
    def your_cost_function(x, func_num):
        # Define your cost function here
        return np.sum(x ** 2)


    def objfun_cls(Soln):
        Fitn = np.zeros(Soln.shape[0])
        dimension = len(Soln.shape)
        if dimension == 2:
            for i in range(Soln.shape[0]):
                sol = np.round(Soln[i, :]).astype(np.int16)
                Fitn[i] = np.random.rand()
            return Fitn
        else:
            sol = np.round(Soln).astype(np.int16)
            Fitn = np.random.rand()
            return Fitn


    # N = 50  # Number of search agents
    # T = 1000  # Maximum number of iterations
    # lb = -5  # Lower bound
    # ub = 5  # Upper bound
    # dim = 30  # Number of variables
    # func_num = 1  # Example function number
    #
    # best_score, best_pos, SBOA_curve = SBOA(N, T, lb, ub, dim, your_cost_function, func_num)
    # print("Best Score:", best_score)
    # print("Best Position:", best_pos)

    from numpy import matlib

    Npop = 10
    Chlen = 3  # Hidden Neuron Count, Epoch, Activation Function in RegionViT based Adaptive ResidualDensenet
    xmin = matlib.repmat(np.asarray([5, 5, 1]), Npop, 1)
    xmax = matlib.repmat(np.asarray([255, 50, 5]), Npop, 1)
    fname = objfun_cls
    initsol = np.zeros((Npop, Chlen))
    for p1 in range(initsol.shape[0]):
        for p2 in range(initsol.shape[1]):
            initsol[p1, p2] = np.random.uniform(xmin[p1, p2], xmax[p1, p2])
    Max_iter = 50

    print("SBOA...")
    [bestfit1, fitness1, bestsol1, time1] = SBOA(initsol, fname, xmin, xmax, Max_iter)  # TFMOA
