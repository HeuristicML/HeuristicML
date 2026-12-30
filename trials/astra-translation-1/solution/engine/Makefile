CXXFLAGS=-O3 -std=c++17 -fopenmp -march=native -ffast-math -Wall -DNDEBUG
O=align.o morph.o class.o order.o context.o lm.o table.o decode.o cloze.o rank.o combine.o main.o
translate: $(O)
	$(CXX) $(CXXFLAGS) -o $@ $^
%.o: %.cc
	$(CXX) $(CXXFLAGS) -MMD -MP -c -o $@ $<
-include $(O:.o=.d)
