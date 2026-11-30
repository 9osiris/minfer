CXX ?= g++
CXXFLAGS ?= -O2 -std=c++17 -Wall -Wextra -Isrc

all: minfer test_minfer

minfer: src/cli.cpp src/model.cpp src/minfer.h src/model.h
	$(CXX) $(CXXFLAGS) src/cli.cpp src/model.cpp -o minfer

test_minfer: tests/test_minfer.cpp src/model.cpp src/minfer.h src/model.h
	$(CXX) $(CXXFLAGS) tests/test_minfer.cpp src/model.cpp -o test_minfer

test: test_minfer
	./test_minfer

clean:
	rm -f minfer test_minfer
