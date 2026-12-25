There is a fast computer as test platform called ook.
It is a Ryzen9 5900x with 12 SMT2 cores.
There are no thermal contraints but note that total power is limited to about 170W so if all cores are active they are running slower.
For peak inference performance the optimum number of threads is not clear but probably in the range of 10 to 12. The machine has 24 threads.

Key exchange has been done for the default windows user.
ssh ook

/media/tobiulla/Ook1 contains the gguf files
gemma-4-E2B-it-UD-IQ3_XXS.gguf has been copied over.

/media/tobiulla/Ook1/forks/llama.cpp contains the DNA fork with build/bin 

compile with 
cmake -B build -DBUILD_SHARED_LIBS=OFF -DLLAMA_CURL=OFF
cmake --build build --config Release -j24 


