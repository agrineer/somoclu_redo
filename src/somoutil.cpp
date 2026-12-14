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

#include <cstdlib>
#include <iostream>
#include <sstream>

#include <stdlib.h>
#include <string.h>
#include <unistd.h>
#include <getopt.h>

#include "somoclu.h"
#include "somoutil.h"
#include "io.h"            // consider removing cli_abort below

using namespace std;


void printUsage() {
    cout << "Usage:\n" \
         "     [mpirun -np NPROC] somoclu [OPTIONs] INPUT_FILE OUTPUT_PREFIX\n" \
         "Arguments:\n" \
         "     -c FILENAME           Specify an initial map.codebook for the map.\n" \
         "                           give RANDOM_DATA if random data samples are used to initialze the codebook.\n" \
	 "                           leave empty for random value initialization the codebook.\n" \
         "     -d NUMBER             Coefficient in the Gaussian neighborhood function exp(-||x-y||^2/(2*(coeff*radius)^2)) (default: 0.5)\n" \
         "     -D NORM               Norm to be used among vectors: euclidean, norm-inf or norm-p with any real p > 0 (default: euclidean)\n" \
         "     -e NUMBER             Maximum number of epochs (default: " << N_EPOCH << ")\n" \
         "     -g TYPE               Grid type: rectangular or hexagonal (default: rectangular)\n"\
         "     -h, --help            This help text\n" \
         "     -k NUMBER             Kernel type (default: " << KERNEL_TYPE << "): \n" \
         "                              0: Dense CPU\n" \
         "                              1: Dense GPU\n" \
         "                              2: Sparse CPU\n" \
         "     -l NUMBER             Starting learning rate (default: 0.1)\n" \
         "     -L NUMBER             Finishing learning rate (default: 0.01)\n" \
         "     -m TYPE               Map type: planar or toroid (default: planar) \n" \
         "     -n FUNCTION           Neighborhood function (bubble or gaussian, default: gaussian)\n"\
         "     -p NUMBER             Compact support for Gaussian neighborhood (0: false, 1: true, default: 1)\n"\
         "     -r NUMBER             Start radius (default: half of the map in direction min(x,y))\n" \
         "     -R NUMBER             End radius (default: 1)\n" \
         "     -s NUMBER             Save interim files (default: 0):\n" \
         "                              0: Do not save interim files\n" \
         "                              1: Save U-matrix only\n" \
         "                              2: Also save map.codebook and best matching neurons\n" \
         "     -t STRATEGY           Radius cooling strategy: linear or exponential (default: linear)\n" \
         "     -T STRATEGY           Learning rate cooling strategy: linear or exponential (default: linear)\n" \
         "     -v NUMBER             Verbosity level, 0-2 (default: 0)\n" \
         "     -x, --columns NUMBER  Number of columns in map (size of SOM in direction x) (default: " << N_SOM_X << ")\n" \
         "     -y, --rows NUMBER     Number of rows in map (size of SOM in direction y) (default: " << N_SOM_Y << ")\n" \
         "Examples:\n" \
         "     somoclu data/rgbs.txt data/rgbs\n"
         "     mpirun -np 4 somoclu -k 0 -x 20 -y 20 data/rgbs.txt data/rgbs\n";
}

// set variable values to use
void processCommandLine( int argc, char  **argv,
			 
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
 			 
			 unsigned int *verbose ) {

  // setting default values
  *nSomX = 50;
  *nSomY = 50;
  *gridType = "rectangular";

  *nEpoch = 10;
  
  *gaussian = 1;
  *vect_distance = "euclidean";
  *std_coeff = 0.5;

  *radius0 = 0;
  *radiusN = 0;
  *radiusCooling = "linear";
  
  *scale0 = 0.0;
  *scaleN = 0.01;
  *scaleCooling = "linear";
  
  *kernelType = 0;
  *mapType = "planar";
  *snapshots = 0;
  *compactSupport = 1;
  *verbose = 0;
    
  string neighborhood_function = "gaussian";
    
  static struct option long_options[] = {
    {"help",  no_argument,       0,  'h'},
    {"rows",  required_argument, 0, 'y'},
    {"columns",    required_argument, 0, 'x'},
    {0, 0, 0, 0}
  };
    
  int c;
  extern int optind, optopt;
  int option_index = 0;
  while (( c = getopt_long (argc, argv,
			     "hx:y:d:D:e:g:k:l:m:n:p:r:s:t:v:c:L:R:T:",
                             long_options, &option_index)) != -1 ) {
    switch (c) {
    case 'c':
      *initialCodebookFilename = optarg;
      break;
      
    case 'd':
      *std_coeff = atof(optarg);
      if (*std_coeff <= 0) {
	cli_abort("The argument of option -l should be a positive float.");
      }
      break;
      
    case 'e':
      *nEpoch = atoi(optarg);
      if (*nEpoch <= 0) {
	cli_abort("The argument of option -e should be a positive integer.");
      }
      break;
      
    case 'h':
      printUsage();
      exit(0);
      break;
      
    case 'k':
      *kernelType = atoi(optarg);
      if (*kernelType > SPARSE_CPU) {
	cli_abort("The argument of option -k should be a valid kernel.");
      }
      break;
      
    case 'n':
      neighborhood_function = optarg;
      if (neighborhood_function == "bubble") {
	*gaussian = 0;
      } else if (neighborhood_function == "gaussian") {
	*gaussian = 1;
      } else {
	cli_abort("The argument of option -n should be either bubble or Gaussian.");
      }
      break;
      
    case 'D':
      *vect_distance = optarg;
      float p;
      if (!(*vect_distance == "euclidean" || *vect_distance == "norm-inf" \
	    || (vect_distance->substr(0, 5) == "norm-"			\
		&& sscanf(vect_distance->c_str() + 5, "%f", &p) == 1 && p > 0)) ) {
	cli_abort("The argument of option -D should be either euclidean or norm-p (with p being a float > 0) or norm-inf.");
            }
      break;
      
    case 'p':
      *compactSupport = atoi(optarg);
      if (*compactSupport != 0 && *compactSupport != 1) {
	cli_abort("The argument of option -g should be either 0 (false) or 1 (true).");
            }
      break;
      
    case 'm':
      *mapType = optarg;
      if (*mapType != "planar" && *mapType != "toroid") {
	cli_abort("The argument of option -m should be either planar or toroid.");
      }
      break;
      
    case 'g':
      *gridType = optarg;
      if (*gridType != "rectangular" && *gridType != "hexagonal") {
	cli_abort("The argument of option -h should be either rectangular or hexagonal.");
      }
      break;
      
    case 'r':
      *radius0 = atof(optarg);
      if (*radius0 <= 0) {
	cli_abort("The argument of option -r should be a positive integer.");
      }
      break;
      
    case 'R':
      *radiusN = atof(optarg);
      if (*radiusN <= 0) {
	cli_abort("The argument of option -R should be a positive integer.");
      }
      break;
      
    case 't':
      *radiusCooling = optarg;
      if (*radiusCooling != "linear" && *radiusCooling != "exponential") {
	cli_abort("The argument of option -t should be linear or exponential.");
      }
      break;
      
    case 'l':
      *scale0 = atof(optarg);
      if (*scale0 <= 0) {
	cli_abort("The argument of option -l should be a positive float.");
      }
      break;
      
    case 'L':
      *scaleN = atof(optarg);
      if (*scaleN <= 0) {
	cli_abort("The argument of option -L should be a positive float.");
      }
      break;
      
    case 'T':
      *scaleCooling = optarg;
      if (*scaleCooling != "linear" && *scaleCooling != "exponential") {
	cli_abort("The argument of option -T should be linear or exponential.");
      }
      break;
      
    case 's':
      *snapshots = atoi(optarg);
      if (*snapshots > 2) {
	cli_abort("The argument of option -s should be 0, 1, or 2.");
      }

      break;
      
    case 'v':
      *verbose = atoi(optarg);
      if (*verbose > 2) {
	cli_abort("The argument of option -v should be 0, 1, or 2.");
      }
      break;
      
    case 'x':
      *nSomX = atoi(optarg);
      if (*nSomX <= 0) {
	cli_abort("The argument of option -x should be a positive integer.");
      }
      break;
      
    case 'y':
      *nSomY = atoi(optarg);
      if (*nSomY <= 0) {
	cli_abort("The argument of option -y should be a positive integer.");
      }
      break;
      
    case '?':
      if (optopt == 'e' || optopt == 'k' || optopt == 's' ||
	  optopt == 'x'    || optopt == 'y') {
	stringstream sstm;
	sstm << "Option -" <<  optopt << " requires an argument.";
	cli_abort(sstm.str());
      }
      else if (isprint (optopt)) {
	stringstream sstm;
	sstm << "Unknown option -" << optopt;
	cli_abort(sstm.str());
      }
      else {
	stringstream sstm;
	sstm << "Unknown option character `\\x" << optopt << "'";
	cli_abort(sstm.str());
      }
      
    default:
      abort ();
    }
  }
    
  if (argc - optind != 2) {
    cli_abort("Incorrect number of mandatory parameters");
  }

  *inFilename = argv[ optind++ ];
  *outPrefix = argv[ optind++ ];
}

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
		unsigned nVectorsPerRank ) {

  fprintf( stderr, "\n###################################################\n\n");
  fprintf( stderr, "Rank=%d\n\n", rank );

  if ( rank == 0 ) {
    
    fprintf( stderr, "inFilename=%s\n", inFileName.c_str() );
    fprintf( stderr, "outPrefix=%s\n", outPrefix.c_str() );
    fprintf( stderr, "initialCodebookFilename=%s\n\n",
	     initialCodebookFilename.c_str() );
  }
  
  fprintf( stderr, "nSomX=%d\n", nSomX );
  fprintf( stderr, "nSomY=%d\n", nSomY );
  fprintf( stderr, "gridType=%s\n\n", gridType.c_str() );
 
  fprintf( stderr, "nEpoch=%d\n\n", nEpoch );
  
  fprintf( stderr, "gaussian=%d\n", gaussian );
  fprintf( stderr, "vect_distance=%s\n", vect_distance.c_str() );

  fprintf( stderr, "std_coeff=%.3f\n\n", std_coeff );

  fprintf( stderr, "radius0=%.3f\n", radius0 );
  fprintf( stderr, "radiusN=%.3f\n", radiusN );
  fprintf( stderr, "radiusCooling=%s\n\n", radiusCooling.c_str() );
  
  fprintf( stderr, "scale0=%.3f\n", scale0 );
  fprintf( stderr, "scaleN=%.3f\n", scaleN );
  fprintf( stderr, "scaleCooling=%s\n\n", scaleCooling.c_str() );

  fprintf( stderr, "kernelType=%d\n", kernelType );
  fprintf( stderr, "mapType=%s\n\n", mapType.c_str() );

  fprintf( stderr, "snapshots=%d\n", snapshots );
  fprintf( stderr, "compactSupport=%d\n", compactSupport );
  fprintf( stderr, "verbose=%d\n\n", verbose );
  
  fprintf( stderr, "Data Attributes:\n" ); 
  fprintf( stderr, "nDimensions=%d\n", nDimensions );
  fprintf( stderr, "nVectors=%d\n", nVectors );
  fprintf( stderr, "zerobased=%d\n", zerobased );
  fprintf( stderr, "nVectorsPerRank=%d\n\n", nVectorsPerRank );
}

// end somoutil.cpp
