#!/bin/bash

RATE=0.1
NEPOCHS=200
OMP_NUM_THREADS=8

rm -f results.txt      # clobber last results file

FILE=ncetin
#mpiexec -machinefile ~/mpd.hosts
#	-c RANDOM_DATA \
#    	-l $RATE -L 0.0001 \

somoclu -x 4 -y 4 \
	-g hexagonal \
	-v 1 -p 1 -k 1\
	-r 2.85 -R 1.0 \
	-t linear -T linear \
	-e $NEPOCHS -d 2.5 -m planar \
	-c RANDOM_DATA \
	./${FILE}.basic ./${FILE}_1

./somo_label.py < ./${FILE}_1.wts > ./${FILE}_1.labels

somclass -f ./${FILE}_1.labels < ./${FILE}.npy > ./${FILE}_1_classified.npy

# 
COUNT=1

while [ $COUNT -lt 11 ]; do

    echo "#---------------------------------------------"
    echo " "
    echo "compare_somoclu: processing count: $COUNT "
    echo " "
    echo "#---------------------------------------------"

    # cluster the data (train)

    #./make_codebook.py > sparse_random.wts # use this to manually initiate a 'codebook'
    # also, saved codebooks can restart processing where it left off
    #time mpiexec -machinefile ~/mpd.hosts
    #	    -c RANDOM_DATA \
    somoclu -x 4 -y 4 \
	    -g hexagonal\
	    -v 1 -p 1 -k 1\
	    -r 2.85 -R 1.0\
	    -t linear -T linear\
	    -e $NEPOCHS -d 2.5 -m planar\
	    -c RANDOM_DATA \
	    ./${FILE}.basic ./${FILE}_2
   
    # convert somoclu weights file to labels file
    ./somo_label.py < ./${FILE}_2.wts > ./${FILE}_2.labels

    # classify *dw.npy
    somclass -f ./${FILE}_2.labels < ./${FILE}.npy > ./${FILE}_2_classified.npy

    echo "compare_somoclu: comparing images ... "
    ./show_diff.py ${FILE} 2>> ./results.txt
    mv transcribed.jpg transcribed_$COUNT.jpg
    mv diff_pixels.jpg diff_pixels_$COUNT.jpg
    sleep 2
    ((COUNT++))  # increment counter
done
