#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Created on Tue Mar 19 18:12:54 2024

@author: johnpainuvila
"""

import PythonModule as pro

# Plots of increasing R star Reynolds number
pro.Model(61, 1, 1000, 1, 4, 6, 8, 1000)
pro.Model(61, 1, 3000, 1, 4, 6, 8, 1000)
pro.Model(61, 1, 5000, 1, 4, 6, 8, 1000)

# Plots of increasing mesh grid size n
pro.Model(71, 1, 1000, 1, 4, 6, 8, 1000)
pro.Model(51, 1, 1000, 1, 4, 6, 8, 1000)
pro.Model(31, 1, 1000, 1, 4, 6, 8, 1000)

# Plot to show the rate of convergence of psi and omega 
pro.convergence_plotter(61, 1, 1000, 1, 4, 6, 8, 1000)
