#!/bin/bash
export LC_ALL=C
cat log_Conga.txt| grep Throughput | sed -e "s/Throughput: //" | sed -e "s/ Kbps//g"> flow_b_conga.log
cat log_Conga.txt| grep "Start Time:" | sed -e 's/^.*Time: //' > flow_time_conga.log
cat log_Conga.txt | grep "Flow ID" | sed -e "s/^.*Src Addr //" | sed -e 's\Dst Addr \\g' > flow_src_dst_conga.log
cat log_Conga.txt| grep "Total Size" | sed -e 's/Total Size rx=//' | sed -e 's/, tx=/ /g' > flow_rx_tx_conga.log

cat log_ECMP.txt| grep Throughput | sed -e "s/Throughput: //" | sed -e "s/ Kbps//g"> flow_b_ecmp.log
cat log_ECMP.txt| grep "Start Time:" | sed -e 's/^.*Time: //' > flow_time_ecmp.log
cat log_ECMP.txt | grep "Flow ID" | sed -e "s/^.*Src Addr //" | sed -e 's\Dst Addr \\g' > flow_src_dst_ecmp.log
cat log_ECMP.txt| grep "Total Size" | sed -e 's/Total Size rx=//' | sed -e 's/, tx=/ /g' > flow_rx_tx_ecmp.log

cat log_Conga.txt| grep "from sink: " | sed -e "s/^.* from sink: //g" > flow_filesize_conga.log
cat log_ECMP.txt| grep "from sink: " | sed -e "s/^.* from sink: //g" > flow_filesize_ecmp.log

paste flow_src_dst_ecmp.log flow_rx_tx_ecmp.log flow_b_ecmp.log flow_time_ecmp.log flow_filesize_ecmp.log | column -s $' ' -t > flow_ecmp_bak.log

paste flow_src_dst_conga.log flow_rx_tx_conga.log flow_b_conga.log flow_time_conga.log flow_filesize_conga.log | column -s $' ' -t > flow_conga_bak.log


awk 'BEGIN{sum1=0; sum2=0; sum3=0; sum4=0; sum5=0; print "# src dst rx tx b t fs b.fs"} {$(NF+1)=$7*$5; sum1+=$7*$5; sum2+=$7; sum3+=$6; sum4+=1; sum5+=$7; print} END{print "#wb="sum1/sum2", wt="sum3/sum4" , fs="sum5/sum4;}' flow_ecmp_bak.log > results_ecmp.log

awk 'BEGIN{sum1=0; sum2=0; sum3=0; sum4=0; sum5=0; print "# src dst rx tx b t fs b.fs"} {$(NF+1)=$7*$5; sum1+=$7*$5; sum2+=$7; sum3+=$6; sum4+=1; sum5+=$7; print} END{print "#wb="sum1/sum2", wt="sum3/sum4" , fs="sum5/sum4;}' flow_conga_bak.log > results_conga.log

#rm flow_*

cat log_Conga.txt | grep "Flow from server" | sed -e "s/^.*with flow size: //" | sed -e "s/\[start time: //g" | sed -e "s/\]//g" | sort -k 2n > gen_conga.log
cat log_ECMP.txt | grep "Flow from server" | sed -e "s/^.*with flow size: //" | sed -e "s/\[start time: //g" | sed -e "s/\]//g" | sort -k 2n > gen_ecmp.log

#cat log_ECMP.txt | grep "on port" | sed -e "s/^.* on port: //g" | sed -e "s/ with flow.*//g" > ports_ecmp.log
#cat log_Conga.txt | grep "on port" | sed -e "s/^.* on port: //g" | sed -e "s/ with flow.*//g" > ports_conga.log

#sort ports_ecmp.log | uniq -c > ports_ecmp.log.sorted
#sort ports_conga.log | uniq -c > ports_conga.log.sorted

cat log_ECMP.txt| grep "Start Tx" | sed -e "s/^.*Start Tx: //g" | sed -e "s/Last Tx: //g" > start_end_tx_ecmp.log
cat log_ECMP.txt| grep "Start Rx" | sed -e "s/^.*Start Rx: //g" | sed -e "s/Last Rx: //g" > start_end_rx_ecmp.log

cat log_Conga.txt| grep "Start Tx" | sed -e "s/^.*Start Tx: //g" | sed -e "s/Last Tx: //g" > start_end_tx_conga.log
cat log_Conga.txt| grep "Start Rx" | sed -e "s/^.*Start Rx: //g" | sed -e "s/Last Rx: //g" > start_end_rx_conga.log

python3 number_evolution.py start_end_tx_ecmp.log > flow_evolution_ecmp.log
python3 number_evolution.py start_end_tx_conga.log > flow_evolution_conga.log
