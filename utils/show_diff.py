#! /usr/bin/env python3

#  show_diff.py
# 
#  show_diff.py Copyright (C) 2020-2026 Scott L. Williams.
# 
#  This program is free software; you can redistribute it and/or modify
#  it under the terms of the GNU General Public License as published by
#  the Free Software Foundation; either version 3 of the License, or
#  (at your option) any later version.
# 
#  This program is distributed in the hope that it will be useful,
#  but WITHOUT ANY WARRANTY; without even the implied warranty of
#  MERCHANTABILITY or FITNESS FOR A PARTICULAR PURPOSE.  See the
#  GNU General Public License for more details.
# 
#  You should have received a copy of the GNU General Public License
#  along with this program; if not, write to the Free Software
#  Foundation, Inc., 59 Temple Place, Suite 330, Boston, MA  02111-1307  USA
#

# show the pixel difference between two differently labeled images

show_diff_copyright = 'show_diff.py Copyright (c) 2020-2026 Scott L. Williams, released under GNU GPL V3.0'

import os
import sys
import math
import getopt
import pickle
import itertools
import numpy as np

from render import render
from npy_src import npy_src
from ezprint import eprint, eprints

#from scipy.sparse import csr_matrix
#from sklearn.metrics import DistanceMetric
#from sklearn.metrics.pairwise import cosine_similarity

# ----------------------------------------------------------------------------

# some globals
myname = os.path.basename(__file__)[:-3] # no need for .py suffix
spinner = itertools.cycle( ['\\','-', '|', '-', '/', '-','|'] ) # spinner chars
year = '2022'
#som = 'msom'

# exhaustively run through LUT permutations for least pixel
# difference between clusters with impresivelly effective.
# however the brute force approach takes (lots of) time.
# ie. for a lut of 12 elements it takes 12! (479,001,600) iterations
def compare_luts( imagepath1, imagepath2, nlabels ):
    
    eprint( myname + ': comparing images: ', imagepath1, 'and', imagepath2 )

    # instantiate source op for first image
    src1 = npy_src.npy_src()
    src1.p.filepath = imagepath1
    src1.run()

    # second image
    src2 = npy_src.npy_src()
    src2.p.filepath = imagepath2
    src2.run()
    
    if src1.sink.shape != src2.sink.shape:
        eprint( myname + ': image sizes do not match..exiting.' )
        sys.exit( 2 )

    # generate unique LUT values, ie. 0,1,2,3,...,N-1
    invalues = [i for i in range(nlabels) ] # find unique permutations
                                            # for this array

    # test each LUT for minimum pixel difference
    mindiff = math.inf
    minlut = None
    lut = None
    i = 0
    for l in itertools.permutations( invalues ):

        if i%100000 == 0:
            eprint( myname + ': i=', i, 'mindiff=', mindiff,
                    'lut:', minlut, 'last lut:', lut )
            
        # get the LUT permutation
        lut = np.array( l )
        
        # transcribe labels from first run for comparison
        second = lut[ src2.sink ].astype( np.uint8 )

        # take the difference
        diff = src1.sink - second
        mask = (diff != 0)             # mask is logical False, True

        # highlight pixels in white that are different
        out = np.zeros( src1.sink.shape, dtype=np.uint8 )
        np.putmask( out, mask, 255 )

        count = np.count_nonzero( out )
        if count < mindiff:
            minlut = lut;
            mindiff = count
            
        i += 1
        
    return minlut

# use a metric to measure closeness
def distance( neurons1, neurons2 ):

    nlabels = len( neurons1 )
    if nlabels != len( neurons2 ):
        eprint( myname + ': number of labels do not match ... exiting.' )

    ndims = len( neurons1[0] )
    if ndims != len( neurons2[0] ):
        eprint( myname+ ': number of neuron dimensions do not match ... exiting.' )
 
    # allocate array of all distance
    arr = [ [0 for i in range( nlabels ) ] for j in range( nlabels ) ]

    # array of vector distances
    for j in range( nlabels ):
        for i in range( nlabels ):
            
            # euclidean
            arr[j][i] = math.sqrt(sum(pow(a-b,2) for a, b in zip(neurons1[j],neurons2[i]) ) )

            # manhattan
            #arr[j][i] = sum(abs(a-b) for a,b in zip(neurons1[j], neurons2[i]) )
                
    labelmap = []

    for l in range( nlabels ):
    
        # find next minimum and unique indices
        mindist = math.inf
        for j in range( nlabels ):
            for i in range( nlabels ):
                
                found = False
                for k in range( l ):
                    
                    if i == labelmap[k][0]:
                        found = True
                        
                    if j == labelmap[k][1]:
                        found = True
                        
                if not found and arr[j][i] < mindist:
                    mindist = arr[j][i]
                    ij = j
                    ii = i

        labelmap.append( [ ii, ij, mindist ] )

    labelmap = sorted( labelmap )
    
    lut = np.empty( (nlabels), dtype=np.int8 )
    for i  in range(nlabels ):
        lut[i] = labelmap[i][1]

    return lut
'''
def my_cosine_similarity(matrix1, matrix2):
    
    dot_product = np.dot(matrix1, matrix2.T)
    norm_matrix1 = np.linalg.norm(matrix1, axis=1)
    norm_matrix2 = np.linalg.norm(matrix2, axis=1)
    similarity = dot_product / (norm_matrix1[:, np.newaxis] * norm_matrix2)
    return similarity

# use a metric to measure closeness
def distance( neurons1, neurons2 ):

    if (neurons1.shape != neurons2.shape ):
        eprint( myname + ': label shapes do not match ... exiting.' )
        sys.exit( 1 )

    nlabels = neurons1.shape[0]
    
    csim = my_cosine_similarity( neurons1, neurons2 )
    cslut = np.empty( (nlabels), dtype=np.int8 )
    for i  in range( nlabels ):
        cslut[i] = np.argmax( csim[:,i] )
    print( cslut )
    
    edist = DistanceMetric.get_metric( 'chebyshev' )
    A = edist.pairwise( neurons1, neurons2 )
    print( A )
    for i  in range( nlabels ):
        cslut[i] = np.argmin( csim[:,i] )
    print( cslut )

    return cslut
'''

def get_label_header( labels ):

    # read header
    found = False
    for line in labels:
        if line.find( 'NEURONS' ) != -1:
            found = True
            break
        
    if not found:
        return None, None

    # read next line for number of labels (neurons) and dimensions
    nlabels,ndims = labels.readline().split()
    nlabels = int( nlabels )
    ndims = int( ndims )

    return nlabels, ndims

def compare_files( filepath1, filepath2 ):
    
    eprint( myname + ': comparing files: ', filepath1,
            'and', filepath2 )

    # first labels file
    labels1 = open( filepath1, 'r' )
    nlabels1, ndims1 = get_label_header( labels1 )
    if nlabels1 == None:
        eprint( myname + ': could not find "NEURONS" flag in ',
                filepath1, ' exiting.')
        sys.exit( 2 )

    # second labels file
    labels2 = open( filepath2, 'r' )
    nlabels2, ndims2 = get_label_header( labels2 )
    if nlabels2 == None:
        eprint( myname + ': could not find "NEURONS" flag in ',
                filepath2, ' exiting.' )
        sys.exit( 2 )
    
    if nlabels1 != nlabels2:
        eprint( myname + ': number of labels do not match...exiting' )
        sys.exit( 2 )
    
    if ndims1 != ndims2:
        eprint( myname + ': number of dimensions do not match...exiting' )
        sys.exit( 2 )
        
    eprint( 'reading label vectors... ' )

    #
    neurons1 = np.empty( (nlabels1, ndims1), dtype=np.float32 )
    neurons2 = np.empty( (nlabels2, ndims2), dtype=np.float32 )

    # populate arrays
    for i in range( nlabels1 ):

        # read and load the weights of first file
        line1 = labels1.readline().split()
 
        # get the neuron weights (vector feature space)
        for j in range( 1, ndims1+1 ):       # skip grey level label
            neurons1[i][j-1] = float( line1[j] )
            #eprints( next(spinner) )
            #eprints('\b')
     
        # second file
        line2 = labels2.readline().split()
        for j in range( 1, ndims2+1 ):       # skip grey level label
            neurons2[i][j-1] = float( line2[j] ) 
            #eprints( next(spinner) )
            #eprints('\b')
   
    # compare arrays

    # get vector similarities
    return distance( neurons1, neurons2 )
# ---------------------------------------------------------------------------

#------------------------------------------------

if __name__ == '__main__':

    poli_home = os.environ[ 'POLI_HOME' ]

    name = sys.argv[1:][0]
    
    filepath1 = name + '_1.labels' 
    filepath2 = name + '_2.labels' 

    # instantiate source and render POLI classes
    rndr = render.render()
    rndr.p.verbose = False
    
    src = npy_src.npy_src()
    src.p.verbose = False
    
    # read cluster labels files and make similarity (lut) map
    lut = compare_files( filepath1, filepath2 )
    eprint( myname + ': using lut: ' + str(lut) )

    # use this for exhaustive approach
    # lut = compare_luts( dirpath1 + 'cluster.npy', dirpath2 +'cluster.npy',12 )
    # eprint( lut )
    #sys.exit( 0 )

    # show the difference
    
    # first source
    src.p.filepath= filepath1[:-7] + '_classified.npy'

    # read the first cluster image
    eprints( 'reading first datafile:  '  + src.p.filepath + '...' )
    src.run()
    eprint( 'done' )
    first = src.sink

    # render the first image
    rndr.source = first
    rndr.readlut( poli_home + '/luts/cetin.lut' )
    rndr.p.filepath = 'first.jpg'  
    rndr.run()

    # second source
    src.p.filepath= filepath2[:-7] + '_classified.npy'

    # read the second cluster image
    eprints( 'reading second datafile: ' + src.p.filepath + '...' )
    src.run()
    eprint( 'done' )
 
    # transcribe labels from first run for comparison
    second = lut[ src.sink ].astype( np.uint8 )

    rndr.source = second
    #rndr.readlut( '../data/luts/eighthbow.lut' )
    rndr.p.filepath = 'transcribed.jpg'  
    rndr.run()

    # take the difference
    diff = second - first
    mask = (diff != 0)             # mask is logical False, True

    # highlight pixels in white that are different
    out = np.zeros( src.sink.shape, dtype=np.uint8 )
    np.putmask( out, mask, 255 )

    count = np.count_nonzero( out )
        
    # number pixels =  nx*ny
    npix = src.sink.shape[0]*src.sink.shape[1]
    pcent = (count/float(npix))*100

    # report to terminal
    ostr = 'num of diff pixels=' + '%d,'%count + ' % diff=' + '%.2f'%pcent
    eprint( ostr )

    rndr.source = out
    rndr.readlut( poli_home + '/luts/rainbow.lut' )
    rndr.p.filepath = 'diff_pixels.jpg'  
    rndr.run()

    eprint( myname + ': done' )
