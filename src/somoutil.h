#include <string>
using namespace std;

#ifndef SOMOUTIL_H
#define SOMOUTIL_H

// Default parameters
#define N_EPOCH 10
#define N_SOM_X 50
#define N_SOM_Y 50
#define KERNEL_TYPE 0
#define SNAPSHOTS 0

void printUsage();

void processCommandLine( int argc, char **argv,
			 
			 string *inFilename,
                         string *outPrefix,
			 string *initialCodebookFilename,

			 unsigned int *nSomX,  // net grid size in X and Y (2-D)
			 unsigned int *nSomY,
			 string *gridType,

			 unsigned int *nEpoch, // number of epochs

			 unsigned int *gaussian,
			 string *vect_distance,
			 float *std_coeff,

                         float *radius0,
			 float *radiusN,
                         string *radiusCooling,
			 
                         float *scale0,
			 float *scaleN,
                         string *scaleCooling,
			 
			 unsigned int *kernelType,
			 string *mapType,
			 
                         unsigned int *snapshots,
			 unsigned int *compactSupport,
			 
			 unsigned int *verbose );

void printvars( int rank,
		
	        string inFileName,
                string outPrefix,
		string initialCodebookFilename,

		unsigned int nSomX,
		unsigned int nSomY,
		string gridType,
		
		unsigned int nEpoch,

		unsigned int gaussian,
		string vect_distance,
		float std_coeff,

		float radius0,
		float radiusN,
		string radiusCooling,
		
		float scale0,
		float scaleN,
		string scaleCooling,
		
		unsigned int kernelType,
		string mapType,
		
		unsigned int snapshots,
		unsigned int compactSupport,
		
		unsigned int verbose,
		
		unsigned int nDimensions,
		unsigned int nVectors,
		
		bool zerobased,
		unsigned nVectorsPerRank );

#endif

// end somoutil.h
