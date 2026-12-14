/**
 * Self-Organizing Maps on a cluster
 *  Copyright (C) 2013 Peter Wittek
 *  Copyright (c) 2024-2026 Scott L. Williams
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
#include <iostream>
#include <sstream>

#include <stdlib.h>
#include <string.h>
#include <unistd.h>
#include <getopt.h>

#include "somoclu.h"
#include "somoutil.h"
#include "io.h"

using namespace std;

/// For synchronized timing
#ifndef MPI_WTIME_IS_GLOBAL    // ???? where is it used ????
#define MPI_WTIME_IS_GLOBAL 1
#endif

int main( int argc, char **argv ) {
  
  int rank = 0;
  int nProcs = 1; // set these in case MPICH not being used
    
#ifdef HAVE_MPI
  // get mpich variable values
  MPI_Init( &argc, &argv );
  MPI_Comm_rank( MPI_COMM_WORLD, &rank );
  MPI_Comm_size (MPI_COMM_WORLD, &nProcs );
  MPI_Barrier( MPI_COMM_WORLD );
#endif

  // default values and user values are set in
  // processCommand() in somoutil.cpp

  string inFilename;     // do not initialze; get checked if empty later
  string outPrefix;
  string initialCodebookFilename;
    
  unsigned int nSomX; // grid size
  unsigned int nSomY;
  
  string gridType;
  char *gridTypeCStr = new char[256]; // cast as char buffer for MPI routines

  unsigned int nEpoch;

  unsigned int gaussian;
  string vect_distance;
  char *vect_distanceCStr = new char[256];

  float std_coeff;

  float radius0;
  float radiusN;
  string radiusCooling;
  char *radiusCoolingCStr = new char[256];
  
  float scale0;
  float scaleN;
  string scaleCooling;
  char *scaleCoolingCStr = new char[256];
  
  unsigned int kernelType;

  string mapType;
  char *mapTypeCStr = new char[256];
   
  unsigned int snapshots;
  unsigned int compactSupport;

  unsigned int verbose;

  // -----------------------------------------------------------------------------
  
  float *dataRoot = NULL;
  unsigned int nDimensions = 0;
  unsigned int nVectors = 0;
  bool zerobased = false;

  unsigned int nVectorsPerRank;

  // ------------------------------------------------------------------------------
  
  // rank 0 extracts parameters and distributes to other ranks
  if (rank == 0) {
    
    fprintf( stderr, "somoclu: MPI number of cores=%d\n", nProcs );
    processCommandLine( argc, argv,
			
			&inFilename,
			&outPrefix,
			&initialCodebookFilename,

			&nSomX,
			&nSomY,
			&gridType,			

			&nEpoch,
			
			&gaussian,
			&vect_distance,
			&std_coeff,

			&radius0,
			&radiusN,
			&radiusCooling,
			
			&scale0,
			&scaleN,
			&scaleCooling,
			
			&kernelType,
			&mapType,
			
			&snapshots,
			&compactSupport,
			
			&verbose );
      
#ifndef CUDA
    if( kernelType == DENSE_GPU ) {
      cli_abort( "Somoclu was compiled without GPU support!" );
    }
#endif

    // make string into char array for passing to other ranks
    strcpy( gridTypeCStr,      gridType.c_str() );    
    strcpy( vect_distanceCStr, vect_distance.c_str() );
    strcpy( radiusCoolingCStr, radiusCooling.c_str() );
    strcpy( scaleCoolingCStr,  scaleCooling.c_str() );
    strcpy( mapTypeCStr,       mapType.c_str() );

    // read the input data, return nVectors and nDimensions
    // (by address)
    if ( kernelType == DENSE_CPU || kernelType == DENSE_GPU ) {
      dataRoot = readMatrix( inFilename, nVectors, nDimensions );
    }
    else {
      readSparseMatrixDimensions( inFilename, nVectors,
				  nDimensions, zerobased );
    }

    nVectorsPerRank = ceil( nVectors / (1.0 * nProcs) ); // does last node take up extra?

  } // end if rank == 0

#ifdef HAVE_MPI

  // send parameter values to other ranks
  
  MPI_Bcast( &nSomX,               1, MPI_INT,   0, MPI_COMM_WORLD );
  MPI_Bcast( &nSomY,               1, MPI_INT,   0, MPI_COMM_WORLD );
  MPI_Bcast( gridTypeCStr,       256, MPI_CHAR,  0, MPI_COMM_WORLD );

  MPI_Bcast( &nEpoch,              1, MPI_INT,   0, MPI_COMM_WORLD );
  
  MPI_Bcast( &gaussian,            1, MPI_INT,   0, MPI_COMM_WORLD );
  MPI_Bcast( vect_distanceCStr,  256, MPI_CHAR,  0, MPI_COMM_WORLD );
  MPI_Bcast( &std_coeff,           1, MPI_FLOAT, 0, MPI_COMM_WORLD );

  MPI_Bcast( &radius0,             1, MPI_FLOAT, 0, MPI_COMM_WORLD );
  MPI_Bcast( &radiusN,             1, MPI_FLOAT, 0, MPI_COMM_WORLD );
  MPI_Bcast( radiusCoolingCStr,  256, MPI_CHAR,  0, MPI_COMM_WORLD );
 
  MPI_Bcast( &scale0,              1, MPI_FLOAT, 0, MPI_COMM_WORLD );
  MPI_Bcast( &scaleN,              1, MPI_FLOAT, 0, MPI_COMM_WORLD );
  MPI_Bcast( scaleCoolingCStr,   256, MPI_CHAR,  0, MPI_COMM_WORLD );

  MPI_Bcast( &kernelType,          1, MPI_INT,   0, MPI_COMM_WORLD );
  MPI_Bcast( mapTypeCStr,        256, MPI_CHAR,  0, MPI_COMM_WORLD );

  MPI_Bcast( &snapshots,           1, MPI_INT,   0, MPI_COMM_WORLD );
  MPI_Bcast( &compactSupport,      1, MPI_INT,   0, MPI_COMM_WORLD );
  MPI_Bcast( &verbose,             1, MPI_INT,   0, MPI_COMM_WORLD );

  MPI_Bcast( &nVectors,            1, MPI_INT,   0, MPI_COMM_WORLD );
  MPI_Bcast( &nVectorsPerRank,     1, MPI_INT,   0, MPI_COMM_WORLD );
  MPI_Bcast( &nDimensions,         1, MPI_INT,   0, MPI_COMM_WORLD );

  MPI_Barrier( MPI_COMM_WORLD );
    
#endif

  // reassign back to string for all ranks
  gridType = gridTypeCStr;
  vect_distance = vect_distanceCStr;
  radiusCooling = radiusCoolingCStr;
  scaleCooling = scaleCoolingCStr;
  mapType = mapTypeCStr;

  // no need to keep these
  delete gridTypeCStr;
  delete vect_distanceCStr;
  delete radiusCoolingCStr;
  delete scaleCoolingCStr;
  delete mapTypeCStr;
  
  // report values
  if ( rank == 0 ) {   // change rank number to see what they have
    printvars( rank,
	     
	       inFilename,
	       outPrefix,
	       initialCodebookFilename,

	       nSomX,
	       nSomY,
	     
	       gridType,

	       nEpoch,

	       gaussian,
	       vect_distance,
	       std_coeff,
	       
	       radius0,
	       radiusN,
	       radiusCooling,
	     
	       scale0,
	       scaleN,
	       scaleCooling,
	       
	       kernelType,
	       mapType,

	       snapshots,
	       compactSupport,

	       verbose,

	       nDimensions,
	       nVectors,
	     
	       zerobased,
	       nVectorsPerRank );
  }

  // ---------------------------------------------------------------------
    
  // allocate a buffer for each task (rank)
  float *data = NULL;
  svm_node **sparseData = NULL;

  if (kernelType == DENSE_CPU || kernelType == DENSE_GPU) {
    
#ifdef HAVE_MPI

    // dispatch a portion of the input data to each node
    int size = nVectorsPerRank * nDimensions;
    data = new float[ size ];
    MPI_Scatter( dataRoot,
		 size,
		 MPI_FLOAT,
		 data,
		 size,
		 MPI_FLOAT,
		 0,
		 MPI_COMM_WORLD );
#else
    data = dataRoot;
#endif
  }
  else {   // SPARSE
    
#ifdef HAVE_MPI
    MPI_Bcast( &zerobased, 1, MPI_BYTE, 0, MPI_COMM_WORLD );
#endif
    
    int currentRankProcessed = 0;
    while ( currentRankProcessed < nProcs ) {
      if ( rank == currentRankProcessed ) {
	sparseData = readSparseMatrixChunk( inFilename, nVectors,
					    nVectorsPerRank,
					    rank * nVectorsPerRank,
					    zerobased ? 0 : 1 );
      }
      currentRankProcessed++;
      
#ifdef HAVE_MPI
      MPI_Barrier(MPI_COMM_WORLD);
#endif
    }
  }

  if ( rank == 0 ) {
    
    if ( verbose > 0 ) {
      cout << "nVectors: " << nVectors << " ";
      cout << "nVectorsPerRank: " << nVectorsPerRank << " ";
      cout << "nDimensions: " << nDimensions << " ";
      cout << endl;
    }
  }
    
  Distance *d = 0;
  if ( vect_distance == "norm-inf" ) {
    d = new NormInfDistance( nDimensions );
  }
  
  else {
    if ( strncmp(vect_distance.c_str(), "norm-", 5 ) == 0) {
      
      float p;
      if (sscanf("%f", vect_distance.c_str() + 5, &p) == 1 && p > 0) {
	d = new NormPDistance(nDimensions, p);
      }
      else {
	cerr << "norm-p needs a positive p value (falling back to Euclidean)" << endl;
      }
    }
  }
  
  if (d == 0) {
    d = new EuclideanDistance( nDimensions );
  }

  // each rank has a som
  som map = { nSomX,                                 // grid sizes
	      nSomY,
	      nDimensions,
	      nVectors,
	      mapType,
	      gridType,
	      *d,                                    // distance
	      (float *)NULL,                         // uMatrix
	      new float[ nSomY*nSomX*nDimensions ],  // codebook
	      (int *)NULL };                         // bmus

  Snapshot *snapshot = new Snapshot( snapshots, outPrefix );
  
  if ( rank == 0 ) {

    // populate the main map structure buffers

    map.bmus = new int[ nVectorsPerRank*				\
			int( ceil( nVectors/(double)nVectorsPerRank ) )*2 ];

    map.uMatrix = new float[ nSomX*nSomY ];

    // codebook initialization
    if ( initialCodebookFilename.empty() ) {
      
      // initialize withh random values
      fprintf( stderr,
	       "somoclu: initializing with random values between -1 and 1\n" );
      initializeCodebook( get_wall_time(), map );
      if ( verbose > 0 )  print_codebook( map );
    }

    else {

      // use random vectors from input data file
      if ( initialCodebookFilename == "RANDOM_DATA" ) {
	
	fprintf( stderr,
		 "somoclu: initializing with random vectors from input data file: %s\n",
		 inFilename.c_str() );
	
	initializeCodebookWithRandomData( dataRoot, map );
	if ( verbose > 0 ) print_codebook( map );
      }
      
      else {
    
	unsigned int nSomXY = 0;
	unsigned int tmpNDimensions = 0;
      
	delete [] map.codebook;
	map.codebook = readMatrix( initialCodebookFilename, nSomXY,
				   tmpNDimensions );
      
	if ( tmpNDimensions != nDimensions ) {
	  cli_abort( "Dimension of initial map.codebook does not match data!" );
	}
      
	else {
	  if ( nSomXY / nSomY != map.nSomX) {
	    cli_abort( "Dimension of initial map.codebook does not match specified SOM grid!" );
	  }
	}
	
	if ( verbose > 0 ) {
	  cout << "Read initial map.codebook: " << initialCodebookFilename << "\n";
	  print_codebook( map );	
	}
      }
    }
    
#ifdef HAVE_MPI
    // no need for root data any more if compiled with MPI
    if ( kernelType == DENSE_CPU || kernelType == DENSE_GPU ) {
      delete [] dataRoot;
    }
#endif
  }
  
#ifdef HAVE_MPI
  MPI_Barrier( MPI_COMM_WORLD );
#endif
  
  // training
  really_train( rank,
		data,
		sparseData,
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
		compactSupport == 1,
		gaussian == 1,
		std_coeff,
		verbose,
		snapshot );
  
  
#ifdef HAVE_MPI
  MPI_Barrier( MPI_COMM_WORLD ); // wait for all tasks to complete
#endif

  // save SOM map, u-mat, bmus
  if ( rank == 0 ) {

    print_codebook( map );
    fprintf( stderr, "saving files...\n" );
     
    // save U-mat
    calculateUMatrix( map );
    
    string fname = outPrefix + string( ".umx" );
    int ret = saveUMatrix( fname, map );
    if ( ret != 0 ) {
      fprintf( stderr,"    Failed to save u-matrix %s ", fname.c_str() );
    }
	
    // save BMU file
    fname = outPrefix + string( ".bmu" );
    ret = saveBmus( fname, map );
    if ( ret != 0 ) {
      fprintf( stderr, "   Failed to save bmu file %s ", fname.c_str() );
    }
      
    // save map.codebook
    fname = outPrefix + string(".wts" );
    ret = saveCodebook( fname, map);
    if ( ret != 0 ) {
      fprintf( stderr, "   Failed to save codebook file %s ", fname.c_str() );
    }
      
    delete [] map.uMatrix;
    delete [] map.bmus;
  }

  // for all tasks
  delete [] map.codebook;
  delete d;
    
#ifdef HAVE_MPI
  MPI_Barrier(MPI_COMM_WORLD);
#endif
    
  if ( kernelType == DENSE_CPU || kernelType == DENSE_GPU ) {
    delete [] data;
  }
  else {
    delete [] sparseData;
  }

#ifdef HAVE_MPI    
  MPI_Finalize();
#endif
    
  return 0;
}

/// EOF
