/**
 * Self-Organizing Maps on a cluster
 *  Copyright (C) 2013 Peter Wittek
 *
 * This program is free software: you can redistribute it and/or modify
 * it under the terms of the GNU General Public License as published by
 * the Free Software Foundation, either version 3 of the License, or
 * (at your option) any later version.
 *
 * This program is distributed in the hope that it will be useful,
 * but WITHOUT ANY WARRANTY; without even the implied warranty of
 * MERCHANTABILITY or FITNESS FOR A PARTICULAR PURPOSE.  See the
 * GNU General Public License for more details.
 *
 *  You should have received a copy of the GNU General Public License
 *  along with this program.  If not, see <http://www.gnu.org/licenses/>.
 *
 */


#include <cmath>
#include <cstdlib>
#include <cstring>
#include <iomanip>
#include <iostream>

#ifndef HAVE_MPI
#include <stdexcept>
#endif

#include "somoclu.h"
#include "io.h"

//  Posix/Linux
#include <time.h>
#include <sys/time.h>

double get_wall_time(){
  
    struct timeval time;
    
    if ( gettimeofday(&time,NULL) ) {
        //  Handle error
        return 0;
    }
    
    return (double)time.tv_sec + (double)time.tv_usec * .000001;
}

void cuda_abort( string err ) {
  
#ifdef HAVE_MPI
    int rank = 0;
    MPI_Comm_rank(MPI_COMM_WORLD, &rank);
    if (rank == 0) {
        cerr << "Error: " << err << endl;
    }
    MPI_Abort(MPI_COMM_WORLD, 1);
    
#else
    throw std::runtime_error(err);
#endif  // HAVE_MPI
}

void train_poli( float *data,
		 int data_length,
		 unsigned int nEpoch,		 
		 unsigned int nSomX,
		 unsigned int nSomY,
		 unsigned int nDimensions,
		 unsigned int nVectors,
		 float radius0,
		 float radiusN,
		 string radiusCooling,
		 float scale0,
		 float scaleN,
		 string scaleCooling,
		 unsigned int kernelType,
		 string mapType,
		 string gridType,
		 bool compact_support,
		 bool gaussian,
		 float std_coeff,
		 unsigned int verbose,
		 float *codebook,
		 int codebook_size,
		 int *globalBmus,
		 int globalBmus_size,
		 float *uMatrix,
		 int uMatrix_size,
		 string vect_distance ) {

  // TODO: need to add these variables to train args 
  // string initialCodebookFilename("");
  string outPrefix( "cetin " );
   
  Distance *d = 0;
  float p;
  
  if ( vect_distance == "norm-inf" ) {
    d = new NormInfDistance( nDimensions );
  }
  
  else {
    if ( sscanf(vect_distance.c_str(), "norm-%f", &p) == 1 && p > 0 ) {
      d = new NormPDistance( nDimensions, p );
    }

    else {
      if (vect_distance != "euclidean") {
	cerr << "training: warning: incorrect vect_distance: " \
	     <<vect_distance << " (falling back to euclidean\n";
      }
    }
  }
  
  if (d == 0) {
    d = new EuclideanDistance(nDimensions);
  }
    
  som map = { nSomX,
	      nSomY,
	      nDimensions,
	      nVectors,
	      mapType,
	      gridType,
	      *d,
	      uMatrix,
	      codebook,
	      globalBmus };

  Snapshot *snapshot = new Snapshot(0, outPrefix);
    
  really_train( 0,
		data,
		NULL,
		map,
		nVectors,
		nEpoch,
		radius0,
		radiusN,
		radiusCooling,
		scale0,
		scaleN,
		scaleCooling,
		kernelType,
		compact_support,
		gaussian,
		std_coeff,
		verbose,
		snapshot );
    
    calculateUMatrix( map );
    
} // train_poli

void train_mpi( int itask,
		float *data,
		int data_length,
		unsigned int nEpoch,
	        unsigned int nSomX,
		unsigned int nSomY,
	        unsigned int nDimensions,
		unsigned int nVectorsPerRank,
	        float radius0,
		float radiusN,
		string radiusCooling,
	        float scale0,
		float scaleN,
		string scaleCooling,
	        unsigned int kernelType,
		string mapType,
	        string gridType,
		bool compact_support,
		bool gaussian,
	        float std_coeff,
		unsigned int verbose,	       
	        float *codebook,
		int codebook_size,
	        string vect_distance ) {

  // TODO: need to add these variables to train args 
  // string initialCodebookFilename("");
  string outPrefix( "cetin" );
  
  Distance *d = 0;
  float p;
  
  if ( vect_distance == "norm-inf" ) {
    d = new NormInfDistance(nDimensions);
  }
  
  else {
    if ( sscanf(vect_distance.c_str(), "norm-%f", &p) == 1 && p > 0) {
      d = new NormPDistance(nDimensions, p);
    }
    
    else {
      if (vect_distance != "euclidean") {
    
	cerr << "training: warning: incorrect vect_distance: " \
	     << vect_distance << " (falling back to euclidean)\n";
      }
    }
  }

  if (d == 0) {
      d = new EuclideanDistance( nDimensions );
  }

  int nRanks = 1;
  
#ifdef HAVE_MPI
  MPI_Comm_size( MPI_COMM_WORLD, &nRanks );
#endif
  // adjust for total number of ranks
  unsigned int nVectors = nVectorsPerRank * nRanks;
  
  som map = {
	     nSomX,
	     nSomY,
	     nDimensions,
	     nVectors,
	     mapType,
	     gridType,
	     *d,
	     NULL,                                   // uMatrix,
	     new float[ nSomY*nSomX*nDimensions],    // codebook,
	     NULL };                                 // globalBmus

   Snapshot *snapshot = new Snapshot(0, outPrefix);

   // codebook
   if ( itask == 0 ) {
     
     if (codebook_size/(nSomY*nSomX) != nDimensions ) {
       cli_abort( "Dimension of initial map.codebook does not match data!" );
     }
     
     map.bmus = new int[nVectorsPerRank *				\
			int(ceil(nVectors / (double)nVectorsPerRank)) * 2];
     
     map.uMatrix = new float[nSomX * nSomY];
     
     delete [] map.codebook;
     map.codebook = codebook;     
   }

#ifdef HAVE_MPI
   MPI_Barrier( MPI_COMM_WORLD );
#endif
   
   // TODO: incorporate sparse data ??
   // training
   //cerr << "BEFORE TRAIN" << endl;
   really_train( itask,
		 data,
		 NULL,
		 map,
		 nVectorsPerRank,
		 nEpoch,
		 radius0,
		 radiusN,
		 radiusCooling,
		 scale0,
		 scaleN,
		 scaleCooling,
		 kernelType,
		 compact_support,
		 gaussian,
		 std_coeff,
		 verbose,
		 snapshot );
   
   //cerr << "AFTER TRAIN" << endl;
   // calculateUMatrix(map);
#ifdef HAVE_MPI
   MPI_Barrier( MPI_COMM_WORLD );
#endif
   // save SOM map and u-mat
   if (itask == 0) {

     cerr << "training: saving files..." << endl;
     
     calculateUMatrix( map );

     // save u-matrix
     int ret =  saveUMatrix( outPrefix + string(".umx"), map );
     if (ret < 0)
       cerr << "    Failed to save u-matrix. !" << endl;
     else if (verbose > 0) {
       cerr << "    Done!" << endl;
     }

     // save bmus
     saveBmus( outPrefix + string(".bmu"), map );
      
     // save map.codebook
     saveCodebook( outPrefix + string(".wts"), map );
   }
#ifdef HAVE_MPI
   MPI_Barrier( MPI_COMM_WORLD );
#endif  
   delete [] map.bmus;
   delete [] map.uMatrix;
}

void really_train( int itask,
		   float *data,
		   svm_node **sparseData,
		   som map,
		   unsigned int nVectorsPerRank,
		   unsigned int nEpoch,
		   float radius0,
		   float radiusN,
		   string radiusCooling,
		   float scale0, float scaleN,
		   string scaleCooling,
		   unsigned int kernelType,
		   bool compact_support,
		   bool gaussian,
		   float std_coeff,
		   unsigned int verbose,
		   Snapshot *snapshot ) {
  
  float * X2 = NULL;
  int nProcs = 1;

#ifdef HAVE_MPI
  MPI_Comm_size( MPI_COMM_WORLD, &nProcs );
#endif
  
#ifdef CUDA
  if ( kernelType == DENSE_GPU ) {
    setDevice( itask, nProcs );
    initializeGpu( data, nVectorsPerRank, map );
  }
  //cerr << "rank=" << itask << " after initial GPU" << endl;
#endif

  if ( kernelType == SPARSE_CPU ) {

    // pre-compute the squared norm of all the vectors
    X2 = new float[ nVectorsPerRank ];

    #pragma omp parallel for
    for (omp_iter_t i=0; i<nVectorsPerRank; ++i) {
      if (itask * nVectorsPerRank + i < map.nVectors) {
	float acc=0.f;
	for (unsigned int j=0; sparseData[i][j].index!=-1; ++j) {
	  acc += sparseData[i][j].value * sparseData[i][j].value;
	}
	X2[i] = acc;
      }
    }
  }

  // (re-)initialize map.codebook with random values only if requested
  // through the passed map.codebook -- meaning that the user did not
  // have an initial map.codebook

  if ( map.codebook[0] == 1000 && map.codebook[1] == 2000 ) {
    initializeCodebook( get_wall_time(), map );
  }
   
  // parameters for SOM
  if ( radius0 == 0 ) {
    unsigned int minDim = min( map.nSomX, map.nSomY );
    radius0 = minDim / 2.0f;       // init radius for updating neighbors
  }
  
  if ( radiusN == 0 ) {
    radiusN = 1;
  }
  
  if ( scale0 == 0 ) {
    scale0 = 0.1;
  }

  // training
  unsigned int currentEpoch = 0;             /// 0...nEpoch-1
  while ( currentEpoch < nEpoch ) {

    double epoch_time = get_wall_time();
    
    trainOneEpoch( itask,
		   data,
		   sparseData,
		   X2,
		   map,
		   nEpoch,
		   currentEpoch,
		   nVectorsPerRank,
		   radius0,
		   radiusN,
		   radiusCooling,
		   scale0,
		   scaleN,
		   scaleCooling,
		   kernelType,
		   compact_support,
		   gaussian,
		   std_coeff );
    
    ++currentEpoch;
    
    if (snapshot != NULL && itask == 0) {
      snapshot->write(currentEpoch, map);
    }

    if (itask == 0 && verbose > 0) {
      
      epoch_time = get_wall_time() - epoch_time;
      cerr << "Time for epoch " << currentEpoch << ": " << std::setw(4) << std::setprecision(4) << epoch_time << " ";
      
      if ( (currentEpoch != nEpoch) && (currentEpoch % (nEpoch / 100 + 1) != 0) ) {}
      
      else {
	
	float ratio  =  currentEpoch / (float)nEpoch;
	int   c      =  ratio * 50 + 1;
	
	cerr << std::setw(7) << (int)(ratio * 100) << "% [";
	for (int x = 0; x < c; x++) cerr << "=";
	for (int x = c; x < 50; x++) cerr << " ";

	//fprintf( stderr, "verbose=%d\n", verbose );
	if (verbose == 1) {
	  //cerr << "]\r" << flush;
	  cerr << "\r" << flush;
	}
	else {
	  cerr << "\n" << flush;
	}
      }
    }
  }
  
  if (itask == 0 && verbose > 0) {
    cerr << endl;
  }

  trainOneEpoch( itask,
		 data,
		 sparseData,
		 X2,
		 map,
		 nEpoch,
		 currentEpoch,
		 nVectorsPerRank,
		 radius0,
		 radiusN,
		 radiusCooling,
		 scale0,
		 scaleN,
		 scaleCooling,
		 kernelType,
		 compact_support,
		 gaussian,
		 std_coeff,
		 true );
#ifdef CUDA
  //cerr << "rank=" << itask << " before free GPU" << endl;
  if ( kernelType == DENSE_GPU ) {
    freeGpu();
  }
  //cerr << "rank=" << itask << " after free GPU" << endl;
#endif

  if ( kernelType == SPARSE_CPU ) {
    delete [] X2;
  }
}

float linearCooling( float start, float end, float nEpoch, float epoch ) {
    float diff = (start - end) / (nEpoch-1);
    return start - (epoch * diff);
}

float exponentialCooling( float start,
			  float end,
			  float nEpoch,
			  float epoch ) {
    float diff = 0;
    if (end == 0.0) {
        diff = -log(0.1) / nEpoch;
    }
    else {
        diff = -log(end / start) / nEpoch;
    }
    return start * exp(-epoch * diff);
}

bool isInCodebook( float *v, float *book,
		   unsigned int nDims, unsigned int bsize ) {
  
  unsigned int index;
  bool same;

  /* below doesn't work
  // check each book entry (label)
  for ( unsigned int b=0; b<bsize; b++ ) {
    index = b*nDims;
    if ( equal( begin(v[0]), end(v[0]), begin( book[index+d] ) ) ) return true;
  }
  return false;
  */
  
  // check each book entry (label)
  for ( unsigned int b=0; b<bsize; b++ ) {

    index = b*nDims;

    same = true;
    for ( unsigned int d=0; d<nDims; d++ ) {

      if ( v[d] != book[index+d] ) {
	same = false;
	break;
      }
    }

    if ( same == true ) return true;
  }
  
  return false;
}

void print_vector( float *vector, unsigned int nDims ) {
  
  for ( unsigned int i=0; i<nDims; i++ ) {
    
    fprintf( stderr, "%f ", vector[i] ); fflush(stderr);
  }
  fprintf( stderr, "\n" );
}

void print_codebook( som map ) {

  float *codebook = map.codebook;
  unsigned int size = map.nSomX*map.nSomY;
  unsigned int nDims = map.nDimensions;
  
  fprintf( stderr, "\ncodebook:\n" ); fflush(stderr);
  for ( unsigned int i=0; i<size; i++ ) {

    fprintf( stderr, "entry %d: ", i ); fflush(stderr);
    print_vector( &codebook[i*nDims], nDims );
  }
  
  fprintf( stderr, "\n" ); fflush(stderr);
}

void initializeCodebookWithRandomData( float *data, som map ) {

  bool inCodebook;
  unsigned int size = map.nSomX * map.nSomY;  // grid size or numer of classes
  unsigned int ind;
  float *vector = new float[ map.nDimensions ];

  // set codebook vectors components to infinity for comparison below
  // (eg. don't set to zeros as input may have vector with all zeros and
  // would set up an infinite loop)
  for ( unsigned int i=0; i<size; i++ ) {
    for ( unsigned int j=0; j<map.nDimensions; j++ ) {
      
      map.codebook[ i*map.nDimensions + j ] = INFINITY;
    }
  }
  
  //print_codebook( map );
 
  srand( get_wall_time() );

  for ( unsigned int som_y=0; som_y < map.nSomY; som_y++ ) {
    for ( unsigned int som_x=0; som_x < map.nSomX; som_x++ ) {
      
      // read indexed vector from data and see if it is unique in codebook
      do {

	// generate a random number between 0 and number of vectors (sample size)
	unsigned int index = rand() % map.nVectors;

	// vector values are a series of floats
	for ( unsigned int d=0; d<map.nDimensions; d++ ) {

	  // create the vector as an array of floats
	  vector[d] = data[ index*map.nDimensions + d ];
	}
	
	// check codebook for vector
	inCodebook = isInCodebook( vector, map.codebook,
				   map.nDimensions, size );
	
	if ( inCodebook == false ) {
	  
	  // populate the codebook vector
	  for ( unsigned int d=0; d<map.nDimensions; d++ ) {
	    
	    // index into each dimension
	    ind = som_y*map.nSomX * map.nDimensions + \
	          som_x*map.nDimensions + d;
	      
	    map.codebook[ ind ] = vector[ d ];
	  }
	}
	
      }	while ( inCodebook );
    }
  }

  //print_codebook( map );
}

/** Initialize SOM map.codebook with random values
 * @param seed - random seed
 * @param map.codebook - the map.codebook to fill in
 * @param map.nSomX - dimensions of SOM map in the currentEpoch direction
 * @param map.nSomY - dimensions of SOM map in the y direction
 * @param map.nDimensions - dimensions of a data instance
 */

void initializeCodebook( unsigned int seed, som map ) {
    ///
    /// Fill initial random weights
    ///
    srand( seed );

    #pragma omp parallel for
    for ( omp_iter_t som_y=0; som_y < map.nSomY; som_y++ ) {
        for ( unsigned int som_x=0; som_x < map.nSomX; som_x++ ) {
	  
            for (unsigned int d=0; d < map.nDimensions; d++ ) {
                int w = 0xFFF & rand();
                w -= 0x800;
                map.codebook[ som_y*map.nSomX*map.nDimensions + \
			      som_x*map.nDimensions + d] = (float)w / 4096.0f;
            }
        }
    }
}

void trainOneEpoch( int itask,
		    float *data,
		    svm_node **sparseData,
		    float *X2,
		    som map,
		    unsigned int nEpoch,
		    unsigned int currentEpoch,
		    unsigned int nVectorsPerRank,
		    float radius0,
		    float radiusN,
		    string radiusCooling,
		    float scale0,
		    float scaleN,
		    string scaleCooling,
		    unsigned int kernelType,
		    bool compact_support,
		    bool gaussian,
		    float std_coeff,
		    bool only_bmus) {

  float N = (float)nEpoch;
  float *numerator = NULL;
  float *denominator = NULL;
  float scale = scale0;
  float radius = radius0;
  if (itask == 0 && !only_bmus) {
    
#ifdef HAVE_MPI
    numerator = new float[map.nSomY * map.nSomX * map.nDimensions];
    denominator = new float[map.nSomY * map.nSomX];
    for (unsigned int som_y = 0; som_y < map.nSomY; som_y++) {
      for (unsigned int som_x = 0; som_x < map.nSomX; som_x++) {
	denominator[som_y * map.nSomX + som_x] = 0.0;
	for (unsigned int d = 0; d < map.nDimensions; d++) {
	  numerator[som_y * map.nSomX * map.nDimensions + som_x * map.nDimensions + d] = 0.0;
	}
      }
    }
    
#endif
    
    if (radiusCooling == "linear") {
      radius = linearCooling(radius0, radiusN, N, currentEpoch);
    }
    else {
      radius = exponentialCooling(radius0, radiusN, N, currentEpoch);
    }
    if (scaleCooling == "linear") {
      scale = linearCooling(scale0, scaleN, N, currentEpoch);
    }
    else {
      scale = exponentialCooling(scale0, scaleN, N, currentEpoch);
    }
    //  << "Epoch: " << currentEpoch << " Radius: " << radius << endl;
  }
  
#ifdef HAVE_MPI
  if (!only_bmus) {
    MPI_Bcast( &radius, 1, MPI_FLOAT, 0, MPI_COMM_WORLD );
    MPI_Bcast( &scale, 1, MPI_FLOAT, 0, MPI_COMM_WORLD );
    MPI_Bcast( map.codebook, map.nSomY * map.nSomX * map.nDimensions, MPI_FLOAT,
	       0, MPI_COMM_WORLD);
    }
#endif

    /// 1. Each task fills localNumerator and localDenominator
    /// 2. MPI_reduce sums up each tasks localNumerator and
    /// localDenominator to the root's numerator and denominator.
    switch (kernelType) {
    default:
    case DENSE_CPU:
        trainOneEpochDenseCPU( itask, data, numerator, denominator,
			       map, nVectorsPerRank, radius, scale,
			       compact_support, gaussian, only_bmus, std_coeff);
        break;
    case DENSE_GPU:
#ifdef CUDA
      //cerr << "rank=" << itask << " before trainOneEpochDenseGPU" << endl;
        trainOneEpochDenseGPU( itask, data, numerator, denominator,
                               map, nVectorsPerRank, radius, scale,
                               compact_support, gaussian, only_bmus, std_coeff);
	//cerr << "rank=" << itask << " after trainOneEpochDenseGPU" << endl;

#else
        cuda_abort( "Compiled without CUDA!" );
#endif
        break;
    case SPARSE_CPU:
        trainOneEpochSparseCPU( itask, sparseData, X2, numerator, denominator,
                                map, nVectorsPerRank, radius, scale,
                                compact_support, gaussian, only_bmus,std_coeff);
        break;
    }

    /// 3. Update map.codebook using numerator and denominator
#ifdef HAVE_MPI
    //cerr << "rank=" << itask << " IN last MPI" << endl;
    if (!only_bmus) {
      //cerr << "rank=" << itask << " !only_mbus" << endl;

      MPI_Barrier(MPI_COMM_WORLD);
      //cerr << "rank=" << itask << " after barrier" << endl;

      if (itask == 0 && !only_bmus) {
	//cerr << "rank=" << itask << " before pragma" << endl;

          #pragma omp parallel for
          for (omp_iter_t som_y = 0; som_y < map.nSomY; som_y++) {
              for (unsigned int som_x = 0; som_x < map.nSomX; som_x++) {
		
                  float denom = denominator[som_y * map.nSomX + som_x];
		  
                  if (denom != 0) {
		    
                    for (unsigned int d = 0; d < map.nDimensions; d++) {
		      
                        float newWeight = numerator[ som_y*map.nSomX*map.nDimensions + \
                                                     som_x*map.nDimensions + d]/denom;
			
                        map.codebook[ som_y*map.nSomX*map.nDimensions + \
				      som_x*map.nDimensions + d] = newWeight;
                    }
                  }
              }
          }
	  
	  //cerr << "rank=" << itask << " after pragma" << endl;
          delete [] numerator;
          delete [] denominator;
      }
    }
#endif // HAVE_MPI
}
