for load in 0.5; do   
	mkdir -p results/$load
	for algo in Conga ECMP; do
		time ./ns3 run dc-sim --command-template="%s --spineCount=2 --leafCount=2 --serverCount=8 --linkCount=1 --FlowLaunchEndTime=100 --EndTime=600 --spineLeafCapacity=10 --leafServerCapacity=5 --runMode=$algo --transportProt=Tcp --randomSeed=1 --load=$load --firstLinkAsymetric=true --asymReduction=2 --enableFlowFile=false" &> results/$load/log_$algo.txt
	done
	#parse results
	cp scripts/number_evolution.py results/$load/
	cp scripts/gen_files.sh results/$load/
	cp scripts/gnuplot/*.gp results/$load/
	cd results/$load
	./gen_files.sh
	for f in *.gp; do
		gnuplot $f
	done
	rm *.gp
	cd ../..
	
done

