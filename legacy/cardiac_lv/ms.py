################################################################################
#  This Python file is part of book XXX and accompanies the book:              #
#                                                                              #
#    'Title'                                                                   #
#    R. Weber dos Santos and B. M. Rocha                                       #
#    Springer Briefs                                                           #
#                                                                              #
#  Comments and suggestions can be sent to:                                    #
#     bernardomartinsrocha@ice.ufjf.br                                         #
#                                                                              #
#  The latest version can be downloaded from the web-site:                     #
#     http://github                                                            #
#                                                                              #
#  The code is open source and intended for educational and scientific         #
#  purposes only. If you use this code in your research, the developers        #
#  would be grateful if you could cite the book.                               #
#                                                                              #
#  Disclaimer:                                                                 #
#  The authors reserve all rights but do not guarantee that the code is free   #
#  from errors. Furthermore, the authors shall not be liable in any event      #
#  caused by the use of the program.                                           #
################################################################################

import numpy as np
import matplotlib.pyplot as plt
from math import exp,log,sqrt

#-------------------------------------------------------------------------------

def mitchell_schaeffer(time, variables, istim):
    """
    Colleen C. Mitchell and David G. Schaeffer
    Bulletin of Mathematical Biology (2003) 65, 767-793
    doi:10.1016/S0092-8240(03)00041-7
    A Two-Current Model for the Dynamics of Cardiac Membrane
    """

    # parameters
    v_gate     = 0.13
    tau_in     = 0.3   # ms
    tau_out    = 6.0   # ms
    tau_open   = 120.0 # ms
    tau_closed = 150.0 # ms

    # stimulus
    Jstim = istim

    # get the current value of state variables
    v, h = variables[0], variables[1]
    values = np.zeros(2)

    Jin   = (h*(v*v*(1.0-v)))/tau_in
    Jout  = -v/tau_out

    values[0] = Jin + Jout + Jstim
    values[1] = (1.0-h)/tau_open if v < v_gate else -h/tau_closed

    return values

#------------------------------------------------------------------------------

if __name__ == "__main__":

    # time parameters
    T    = 500 # final time in ms
    dt   = 0.1 # time step in ms
    time = np.arange(0,T+dt,dt)

    v = np.zeros(len(time))
    h = np.zeros(len(time))

    # initial conditions
    v[0] = 0.0
    h[0] = 1.0

    # stimulus protocol
    idurat   = 1.0             # stimulus duration
    istimamp = 0.1             # stimulus amplitude
    istart   = 10.0            # stimulus start
    isend    = istart + idurat # stimulus end

    # time loop
    for i in range(len(time)-1):
        t = time[i]

        # check stimulus
        if(t >= istart and t <= isend):
            stim = istimamp
        else:
            stim = 0.0

        # compute right-hand side of MS cell model
        vars = (v[i], h[i])
        dv, dh = mitchell_schaeffer(t, vars, stim)

        # advance in time with explicit Euler method
        v[i+1] = v[i] + dv * dt
        h[i+1] = h[i] + dh * dt

    # plot variables (v,h) in time
    plt.figure()
    plt.plot(time, v, label="v")
    plt.plot(time, h, label="h")
    plt.title('Mitchell-Schaeffer cell model')
    plt.ylabel('Transmembrane potential (mV)')
    plt.xlabel('Time (ms)')
    plt.legend(loc='best', shadow=True)
    plt.show()

#------------------------------------------------------------------------------
