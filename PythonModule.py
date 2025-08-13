#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Created on Thu Mar 14 01:11:40 2024

@author: johnpainuvila
"""

import matplotlib.pyplot as plt
import numpy as np
from numpy import sin,cos,pi,sqrt
from mpl_toolkits.mplot3d import Axes3D  

def Model(n,L,R_star,U,Front,Back,Height,n_sweeps):
    # Setting parameters
    
    x=np.linspace(0,L,n)                        # x of full plane
    y=np.linspace(0,L,n)                        # y of half plane 
    
    y_full=np.linspace(0,2*L,(2*n)-1)           # y of full plane
    
    h =x[1]-x[0]
    
    R = R_star * (h/L)                          # Grid Reynolds Number
    
    Psi = np.zeros((n+1,n+2))                   # Padded array of stream function, Psi
    Omega = np.zeros((n+1,n+2))                 # Padded array of vorticity, Omega
    
    Front_j = (Front*(n+2))//12                 # Beam position w.r.t i and j
    Back_j = (Back*(n+2))//12                   #
    Top_i = (Height*(n+1))//10                  #
    
    Front_x = x[Front_j-1]                      # Beam position w.r.t x and y
    Back_x = x[Back_j-1]                        #
    Top_y = y[Top_i-1]                          #
    
    X,Y = np.meshgrid(x,y)                      # Mapping X and Y to grid
    X_full,Y_full = np.meshgrid(x,y_full)       #
    
    
    
    # Function to shorten the length of the omega update rule
    def Omega_function(i,j):
        return ((Psi[i-1,j] - Psi[i+1,j]) * (Omega[i,j+1] - Omega[i,j-1]) - (Psi[i,j+1] - Psi[i,j-1]) * (Omega[i-1,j] - Omega[i+1,j]))
    
    
    
    # Updating the Grid
    gamma_Psi = 1.6                             # parameters for successive relaxation method
    gamma_Omega = 0.8                           #
    
    for k in range(n_sweeps):
        
        
        #Boundary conditions applied every sweep
        Psi[:,0] = Psi[:,2]                     # Inlet AB
        Omega[:,1] = 0                          #
        
        Psi[:,n+1] = Psi[:,n-1]                 # Outlet CH
        Omega[:,n+1] = Omega[:,n-1]             #
        
        Psi[0,:] = Psi[2,:] + (2 * h * U)       # Surface BC
        Omega[1,:] = 0                          #
            
        Psi[Top_i,Front_j:Back_j+1] = 0         # Beam Top   
        Omega[Top_i,Front_j:Back_j+1] = (Psi[Top_i-1,Front_j:Back_j+1] + Psi[Top_i+1,Front_j:Back_j+1]) / h**2 
    
        Psi[Top_i:,Front_j] = 0                 # Beam front DE
        Omega[Top_i:,Front_j] = (Psi[Top_i:,Front_j-1] + Psi[Top_i:,Front_j+1]) / h**2
    
        Psi[Top_i:,Back_j] = 0                  # Beam back FG
        Omega[Top_i:,Back_j] = (Psi[Top_i:,Back_j-1] + Psi[Top_i:,Back_j+1]) / h**2
    
        Psi[:,n+1] = Psi[:,n-1]                 # Outlet CH
        Omega[:,n+1] = Omega[:,n-1]             #
        
        Psi[n,:] = 0                            # Centerline AH
        Omega[n,:] = 0                          #
        
        for i in range(1,n):
            for j in range(1,n+1):
                
                old_Psi = Psi[i,j]
                old_Omega = Omega[i,j]
    
    
                #Update rule
                Psi[i,j] = 1/4 * (Psi[i,j+1] + Psi[i,j-1] + Psi[i+1,j] + Psi[i-1,j] - h**2 * Omega[i,j])
                
                Omega[i,j] = 1/4 * (Omega[i,j+1] + Omega[i,j-1] + Omega[i+1,j] + Omega[i-1,j]) - (R/16) * (Omega_function(i,j))
                
    
                           
                new_Psi = Psi[i,j]
                new_Omega = Omega[i,j]
                
                Psi_error = new_Psi - old_Psi
                Omega_error = new_Omega - old_Omega
                
                Psi[i,j] = old_Psi + gamma_Psi * Psi_error
                Omega[i,j] = old_Omega + gamma_Omega * Omega_error
    
                    
    
    # Reapplying Boundary conditions
    Psi[:,0] = Psi[:,2]                     # Inlet AB
    Omega[:,1] = 0                          #
    
    Psi[:,n+1] = Psi[:,n-1]                 # Outlet CH
    Omega[:,n+1] = Omega[:,n-1]             #
    
    Psi[0,:] = Psi[2,:] + (2 * h * U)       # Surface BC
    Omega[1,:] = 0                          #
        
    Psi[Top_i,Front_j:Back_j+1] = 0         # Beam Top   
    Omega[Top_i,Front_j:Back_j+1] = (Psi[Top_i-1,Front_j:Back_j+1] + Psi[Top_i+1,Front_j:Back_j+1]) / h**2 
    
    Psi[Top_i:,Front_j] = 0                 # Beam front DE
    Omega[Top_i:,Front_j] = (Psi[Top_i:,Front_j-1] + Psi[Top_i:,Front_j+1]) / h**2
    
    Psi[Top_i:,Back_j] = 0                  # Beam back FG
    Omega[Top_i:,Back_j] = (Psi[Top_i:,Back_j-1] + Psi[Top_i:,Back_j+1]) / h**2
    
    Psi[:,n+1] = Psi[:,n-1]                 # Outlet CH
    Omega[:,n+1] = Omega[:,n-1]             #
    
    Psi[n,:] = 0                            # Centerline AH
    Omega[n,:] = 0                          #
            
    
    
    # Creating full Grid
    Unpadded_Psi = Psi[1:,1:n+1]
    Unpadded_Omega = Omega[1:,1:n+1]
    
    Psi_flipped = np.flipud(Unpadded_Psi)
    Omega_flipped = np.flipud(Unpadded_Omega) 
    
    Complete_Psi = np.append(Unpadded_Psi[:n-1,:],Psi_flipped,0)            # note: Centerline duplicate removed in this step
    Complete_Omega = np.append(Unpadded_Omega[:n-1,:],Omega_flipped,0)      #
    
    
    
    # Plotting Grids
    fig = plt.figure(figsize=(16, 8))
    ax1 = fig.add_subplot(121)
    plt.contour(X_full,Y_full, Complete_Psi, levels=[-0.5,-0.1,-0.05,-0.01,-0.005,-0.001,-0.0005,-0.0001,-0.00005,-0.00001,0.0001,0.0005,0.001,0.005,0.01,0.05,0.1,0.3,0.5])
    plt.fill([Front_x ,Back_x ,Back_x ,Front_x], [Top_y, Top_y, 2*L-Top_y, 2*L - Top_y], zorder=2)
    plt.plot([Front_x ,Back_x ,Back_x ,Front_x, Front_x], [Top_y, Top_y, 2*L-Top_y, 2*L - Top_y, Top_y], 'k', linewidth=3)
    ax1.set_title(f"Stream Function, R={R_star}")
    ax1.set_xlabel('X')
    ax1.set_ylabel('Y')
   
    ax2 = fig.add_subplot(122)
    plt.contour(X_full,Y_full, Complete_Omega, levels=[0.5,1,1.5,2,3,4,5,6,7,8,9,10],)
    plt.fill([Front_x ,Back_x ,Back_x ,Front_x], [Top_y, Top_y, 2*L-Top_y, 2*L - Top_y], zorder=2)
    plt.plot([Front_x ,Back_x ,Back_x ,Front_x, Front_x], [Top_y, Top_y, 2*L-Top_y, 2*L - Top_y, Top_y], 'k', linewidth=3)
    ax2.set_title(f"Vorticity, R={R_star}")
    ax2.set_xlabel('X')
    ax2.set_ylabel('Y')
    plt.show()
    fig.savefig(f"n={n}, R={R_star}.pdf")
    
def convergence_plotter(n,L,R_star,U,Front,Back,Height,n_sweeps):
    # Setting parameters
    
    x=np.linspace(0,L,n)                        # x of full plane
    y=np.linspace(0,L,n)                        # y of half plane 
    
    y_full=np.linspace(0,2*L,(2*n)-1)           # y of full plane
    
    h =x[1]-x[0]
    
    R = R_star * (h/L)                          # Grid Reynolds Number
    
    Psi = np.zeros((n+1,n+2))                   # Padded array of stream function, Psi
    Omega = np.zeros((n+1,n+2))                 # Padded array of vorticity, Omega
    Psi_error_a = np.zeros((n+1,n+2))
    Omega_error_a = np.zeros((n+1,n+2))
    Psi_RMS = np.zeros(n_sweeps)
    Omega_RMS = np.zeros(n_sweeps)
    
    
    Front_j = (Front*(n+2))//12                 # Beam position w.r.t i and j
    Back_j = (Back*(n+2))//12                   #
    Top_i = (Height*(n+1))//10                  #
    
    
    X,Y = np.meshgrid(x,y)                      # Mapping X and Y to grid
    X_full,Y_full = np.meshgrid(x,y_full)       #
    
    
    
    # Function to shorten the length of the omega update rule
    def Omega_function(i,j):
        return ((Psi[i-1,j] - Psi[i+1,j]) * (Omega[i,j+1] - Omega[i,j-1]) - (Psi[i,j+1] - Psi[i,j-1]) * (Omega[i-1,j] - Omega[i+1,j]))
    
    
    
    # Updating the Grid
    gamma_Psi = 1                             # parameters for successive relaxation method
    gamma_Omega = 1                           #
    
    for k in range(n_sweeps):
        
        
        #Boundary conditions applied every sweep
        Psi[:,0] = Psi[:,2]                     # Inlet AB
        Omega[:,1] = 0                          #
        
        Psi[:,n+1] = Psi[:,n-1]                 # Outlet CH
        Omega[:,n+1] = Omega[:,n-1]             #
        
        Psi[0,:] = Psi[2,:] + (2 * h * U)       # Surface BC
        Omega[1,:] = 0                          #
            
        Psi[Top_i,Front_j:Back_j+1] = 0         # Beam Top   
        Omega[Top_i,Front_j:Back_j+1] = (Psi[Top_i-1,Front_j:Back_j+1] + Psi[Top_i+1,Front_j:Back_j+1]) / h**2 
    
        Psi[Top_i:,Front_j] = 0                 # Beam front DE
        Omega[Top_i:,Front_j] = (Psi[Top_i:,Front_j-1] + Psi[Top_i:,Front_j+1]) / h**2
    
        Psi[Top_i:,Back_j] = 0                  # Beam back FG
        Omega[Top_i:,Back_j] = (Psi[Top_i:,Back_j-1] + Psi[Top_i:,Back_j+1]) / h**2
    
        Psi[:,n+1] = Psi[:,n-1]                 # Outlet CH
        Omega[:,n+1] = Omega[:,n-1]             #
        
        Psi[n,:] = 0                            # Centerline AH
        Omega[n,:] = 0                          #
        
        for i in range(1,n):
            for j in range(1,n+1):
                
                old_Psi = Psi[i,j]
                old_Omega = Omega[i,j]
    
    
                #Update rule
                Psi[i,j] = 1/4 * (Psi[i,j+1] + Psi[i,j-1] + Psi[i+1,j] + Psi[i-1,j] - h**2 * Omega[i,j])
                
                Omega[i,j] = 1/4 * (Omega[i,j+1] + Omega[i,j-1] + Omega[i+1,j] + Omega[i-1,j]) - (R/16) * (Omega_function(i,j))
                
    
                           
                new_Psi = Psi[i,j]
                new_Omega = Omega[i,j]
                
                Psi_error = new_Psi - old_Psi
                Omega_error = new_Omega - old_Omega
                
                Psi[i,j] = old_Psi + gamma_Psi * Psi_error
                Omega[i,j] = old_Omega + gamma_Omega * Omega_error  
                
                Psi_error_a[i,j] = Psi_error
                Omega_error_a[i,j] = Omega_error
        
                
        Psi_RMS[k] = sqrt(np.sum(Psi_error_a**2)/(n*n))
        Omega_RMS[k] = sqrt(np.sum(Omega_error_a**2)/(n*n))
        
    # Plotting Grids
    fig = plt.figure(figsize=(16, 8))
    ax1 = fig.add_subplot(121)
    plt.plot(Psi_RMS)
    ax1.set_title(f"convergence of Psi, R={R_star}")
    ax1.set_xlabel('sweeps')
    ax1.set_ylabel('RMS')
   
    ax2 = fig.add_subplot(122)
    plt.plot(Omega_RMS)
    ax2.set_title(f"convergence of Omega, R={R_star}")
    ax2.set_xlabel('sweeps')
    ax2.set_ylabel('RMS')
    plt.show()
    fig.savefig(f"n={n}, R={R_star}.pdf")
    