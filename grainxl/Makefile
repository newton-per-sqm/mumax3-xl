.PHONY: cpu test
cpu: libgrainxl.so
libgrainxl.so: ../internal/grainxl/core.cpp ../internal/grainxl/core.h
	$(CXX) -std=c++17 -O3 -Wall -Wextra -Werror -fPIC -shared $< -o $@
test: cpu
	python3 -m unittest discover -s tests -v
