#! /usr/bin/env python3

#  make_basic.py Copyright (C) 2020-2026 Scott L. Williams.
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

# convert numpy file to lrn format

make_basic_copyright = 'make_basic.py Copyright (c) 2020-2026 Scott L. Williams, released under GNU GPL V3.0'

import os
import sys
import itertools
import numpy as np

from npy_src import npy_src
from ezprint import eprint, eprints

src = npy_src.npy_src()            # instantiate image source
src.p.filepath = './ncetin.npy'  # data to train on
src.p.mmap = True

outpath = './ncetin.basic'

# ----------------------------------------------------------------------------
# some globals
myname = os.path.basename(__file__)[:-3] # no need for .py suffix
spinner = itertools.cycle( ['\\','-', '|', '-', '/', '-','|'] ) # spinner chars

#------------------------------------------------
if __name__ == '__main__':
    
    # declare version
    eprint( myname +
            ': python version =', sys.version[0:6])
    eprint( myname +
            ': numpy version  =', np.version.version )

    # read the training data
    eprints( 'reading datafile: ' + src.p.filepath + '...' )
    src.run()
    eprint( ' done' )

    numy,numx,ndims = src.sink.shape
    stpixels = str(numy*numx)
    
    basic = open( outpath, 'w' )

    n = 1
    for j in range( 0, numy ):
        for i in range( 0, numx ):

            eprints( '\r' + myname + ': working on sample ' +
                     str(n) + ' of ' + stpixels + ' ' )
            
            # for all vector dim values ...
            for k in range( 0, ndims ):

                #eprints( next(spinner) )
                #eprints('\b')

                v = src.sink[j,i,k]
                if v == 0:
                    basic.write( '0.0\t' )   # slightly improves storage
                else:
                    sv = "%.4f\t" % v
                    basic.write( sv )
                    
            basic.write( '\n' )
            n += 1
            
    basic.close()
    eprint( myname + ': done' )
