
# CMakeList for SOMOCLU_REDO
# written by Scott L Williams

cmake_minimum_required( VERSION 3.24 )

project( SOMOCLU_REDO
	 VERSION     0.1.0
	 DESCRIPTION "Educational package for parallel processing"
	 LANGUAGES   CXX CUDA )

# options are:
# CUDA_DIR=<path/to/cuda>
# MPICH_DIR=<path/to/mpich
# cmake --install-prefix /home/agrineer  -DCUDA_DIR=/usr/local/cuda -DMPICH_DIR=/home/argineer/wrf --fresh ..

# set C++ compiler flags
#set( CMAKE_CUDA_ARCHITECTURES native )
#set( CMAKE_CXX_FLAGS "${CMAKE_CXX_FLAGS} -fPIC -fopenmp -O3 -ffast-math -march=native" )

set( SOMOCLU_INCLUDE "" )

# list of lib modules
set( SOMOCLU_LIB
     src/denseCpuKernels.cpp
     src/julia.cpp
     src/mapDistanceFunctions.cpp
     src/sparseCpuKernels.cpp
     src/training.cpp
     src/uMatrix.cpp )

#---------------------------------------------------------------------------------------------------------
# CUDA LIBRARIES
#---------------------------------------------------------------------------------------------------------

# check if CUDA directory is given
if ( CUDA_DIR )

   # check if given CUDA directory exists
   if ( NOT IS_DIRECTORY ${CUDA_DIR} )
      message( FATAL_ERROR "Cannot find ${CUDA_DIR} ... exiting" )
   else()
      message( STATUS "Found CUDA directory: ${CUDA_DIR}" )
   endif()
   
   # CUDART LIBRARY
   find_library( CUDART_LIB NAMES libcudart.so PATHS ${CUDA_DIR}/lib64 REQUIRED NO_CACHE NO_DEFAULT_PATH )
   
   if ( CUDART_LIB )
      message( STATUS "Using CUDA library: ${CUDART_LIB}" )
   else()
      message( FATAL_ERROR "Cannot find library libcudart.so ... exiting" )
   endif()  

   # CUBLAS LIBRARY
   find_library( CUBLAS_LIB NAMES libcublas.so PATHS ${CUDA_DIR}/lib64 REQUIRED NO_CACHE NO_DEFAULT_PATH )

   if ( CUBLAS_LIB )
     message( STATUS "Using CUDA library: ${CUBLAS_LIB}" )
   else()
     message( FATAL_ERROR "Cannot find library libcublas.so ... exiting" )
   endif()

   # CUDA COMPILER
   set( CMAKE_CUDA_COMPILER ${CUDA_DIR}/bin/nvcc )
   if ( EXISTS ${CMAKE_CUDA_COMPILER} )
      message( STATUS "Using NVCC: ${CMAKE_CUDA_COMPILER}" )
   else()
      message( FATAL_ERROR "Cannot find NVCC Compiler: ${CUDA_DIR}/bin/nvcc .. exiting" )
   endif()

   #set( CMAKE_CUDA_FLAGS_DEBUG "-g -G" )
   set( SOMOCLU_INCLUDE "${SOMOCLU_INCLUDE}" "${CUDA_DIR}/include" )
   set( SOMOCLU_LIB "${SOMOCLU_LIB}" "src/denseGpuKernels.cu" )
  
   add_definitions( -DCUDA )
   
else()
   message( STATUS "NOT using GPU" )	
   
endif()

#---------------------------------------------------------------------------------------------------------
# MPICH LIBRARIES
#---------------------------------------------------------------------------------------------------------

# check if MPICH directory is given
if ( MPICH_DIR )
 
   # check if given MPICH directory exists
   if ( NOT IS_DIRECTORY ${MPICH_DIR} )
      message( FATAL_ERROR "Cannot find ${MPICH_DIR} ... exiting" )
   else()
      message( STATUS "Found MPICH directory: ${MPICH_DIR}" )
   endif()
   
   # MPICH LIBRARY
   find_library( MPICH_LIB NAMES libmpi.so PATHS ${MPICH_DIR}/lib REQUIRED NO_CACHE NO_DEFAULT_PATH )
   
   if ( MPICH_LIB )
      message( STATUS "Using MPICH library: ${MPICH_LIB}" )
   else()
      message( FATAL_ERROR "Cannot find library libmpi.so ... exiting" )
   endif()  

   set( CMAKE_CXX_COMPILER ${MPICH_DIR}/bin/mpic++ )
   if ( NOT EXISTS ${CMAKE_CXX_COMPILER} )
      message( FATAL_ERROR "Cannot find compiler: ${CMAKE_CXX_COMPILER} ... exiting" )
   endif()
   
   set( SOMOCLU_INCLUDE "${SOMOCLU_INCLUDE}" "${MPICH_DIR}/include" )

   add_definitions( -DHAVE_MPI )

else()
   message( STATUS "NOT using MPICH" )
   
endif()

#---------------------------------------------------------------------------------------------------

message( STATUS "Using C++ compiler: ${CMAKE_CXX_COMPILER}" )

include_directories( ${SOMOCLU_INCLUDE} ) 

# make library
add_library( somoclu_redo SHARED ${SOMOCLU_LIB} )

set_target_properties( somoclu_redo PROPERTIES
    CUDA_SEPARABLE_COMPILATION ON
    )

set( CMAKE_CXX_FLAGS "${CMAKE_CXX_FLAGS} -fPIC -fopenmp -O3 -ffast-math -march=native" )

#$<$<COMPILE_LANGUAGE:C>:-Wall>
target_compile_options( somoclu_redo PRIVATE
  $<$<COMPILE_LANGUAGE:C++>: ${CMAKE_CXX_FLAGS} >
  $<$<COMPILE_LANGUAGE:CUDA>: -use_fast_math -Xcompiler "-fPIC -fopenmp -O3 -ffast-math -march=native" > )

# make executable
add_executable( somoclu src/somoclu.cpp src/io.cpp src/somoutil.cpp )

target_link_libraries( somoclu  PRIVATE somoclu_redo gomp stdc++ ${MPI_LIB} ${CUDART_LIB} ${CUBLAS_LIB}  )

install( TARGETS somoclu DESTINATION bin )
install( TARGETS somoclu_redo DESTINATION lib )
