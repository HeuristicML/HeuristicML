CXXFLAGS = -std=gnu++17 -fopenmp -Ofast -fno-strict-aliasing -march=native -mprefer-vector-width=512 -fPIC
objs=proposal.o fisher.o hog.o fusion.o forest.o post2.o fast.o segments.o refine.o
lib.so: $(objs)
	g++ $(CXXFLAGS) -shared $^ `python -c "import glob,numpy,os;print(glob.glob(os.path.dirname(numpy.__file__)+'/../numpy.libs/libopenblas*so')[0])"` -o $@
%.o: %.cpp util.h
	g++ $(CXXFLAGS) -c $< -o $@
