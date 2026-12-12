CXX = /opt/homebrew/bin/mpicxx
CXXFLAGS = -O3 -std=c++17 -Wall -Wextra

all: task_1_matvec/matvec task_2_cannon/cannon task_3_dirichlet/dirichlet

task_1_matvec/matvec: task_1_matvec/matvec.cpp
	$(CXX) $(CXXFLAGS) $< -o $@

task_2_cannon/cannon: task_2_cannon/cannon.cpp
	$(CXX) $(CXXFLAGS) $< -o $@

task_3_dirichlet/dirichlet: task_3_dirichlet/dirichlet.cpp
	$(CXX) $(CXXFLAGS) $< -o $@

.PHONY: all
