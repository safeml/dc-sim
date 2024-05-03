#include "ns3/core-module.h"
#include "ns3/network-module.h"
#include "ns3/internet-module.h"
#include "ns3/point-to-point-module.h"
#include "ns3/applications-module.h"
#include "ns3/flow-monitor-module.h"
#include "ns3/ipv4-conga-routing-helper.h"
#include "ns3/ipv4-global-routing-helper.h"
#include "ns3/ipv4-static-routing-helper.h"
#include "ns3/link-monitor-module.h"
#include "ns3/traffic-control-module.h"

#include <vector>
#include <map>
#include <utility>
#include <set>
#include <numeric>
#include <iostream>
#include <fstream>
#include <string>

#ifndef CDF_H
#define CDF_H

#include <stdio.h>
#include <stdlib.h>

#define TG_CDF_TABLE_ENTRY 32

struct cdf_entry
{
    double value;
    double cdf;
};

/* CDF distribution */
struct cdf_table
{
    struct cdf_entry *entries;
    int num_entry;  /* number of entries in CDF table */
    int max_entry;  /* maximum number of entries in CDF table */
    double min_cdf; /* minimum value of CDF (default 0) */
    double max_cdf; /* maximum value of CDF (default 1) */
};

/* initialize a CDF distribution */
void init_cdf(struct cdf_table *table);

/* free resources of a CDF distribution */
void free_cdf(struct cdf_table *table);

/* get CDF distribution from a given file */
void load_cdf(struct cdf_table *table, const char *file_name);

/* print CDF distribution information */
void print_cdf(struct cdf_table *table);

/* get average value of CDF distribution */
double avg_cdf(struct cdf_table *table);

/* Generate a random value based on CDF distribution */
double gen_random_cdf(struct cdf_table *table);

#endif

/* initialize a CDF distribution */
void init_cdf(struct cdf_table *table)
{
    if(!table)
        return;

    table->entries = (struct cdf_entry*)malloc(TG_CDF_TABLE_ENTRY * sizeof(struct cdf_entry));
    table->num_entry = 0;
    table->max_entry = TG_CDF_TABLE_ENTRY;
    table->min_cdf = 0;
    table->max_cdf = 1;

    if (!(table->entries))
        perror("Error: malloc entries in init_cdf()");
}

/* free resources of a CDF distribution */
void free_cdf(struct cdf_table *table)
{
    if (table)
        free(table->entries);
}

/* get CDF distribution from a given file */
void load_cdf(struct cdf_table *table, const char *file_name)
{
    FILE *fd = NULL;
    char line[256] = {0};
    struct cdf_entry *e = NULL;
    int i = 0;

    if (!table)
        return;

    fd = fopen(file_name, "r");
    if (!fd)
        perror("Error: open the CDF file in load_cdf()");

    while (fgets(line, sizeof(line), fd))
    {
        /* resize entries */
        if (table->num_entry >= table->max_entry)
        {
            table->max_entry *= 2;
            e = (struct cdf_entry*)malloc(table->max_entry * sizeof(struct cdf_entry));
            if (!e)
                perror("Error: malloc entries in load_cdf()");
            for (i = 0; i < table->num_entry; i++)
                e[i] = table->entries[i];
            free(table->entries);
            table->entries = e;
        }

        sscanf(line, "%lf %lf", &(table->entries[table->num_entry].value), &(table->entries[table->num_entry].cdf));

        if (table->min_cdf > table->entries[table->num_entry].cdf)
            table->min_cdf = table->entries[table->num_entry].cdf;
        if (table->max_cdf < table->entries[table->num_entry].cdf)
            table->max_cdf = table->entries[table->num_entry].cdf;

        table->num_entry++;
    }
    fclose(fd);
}

/* print CDF distribution information */
void print_cdf(struct cdf_table *table)
{
    int i = 0;

    if (!table)
        return;

    for (i = 0; i < table->num_entry; i++)
        printf("%.2f %.2f\n", table->entries[i].value, table->entries[i].cdf);
}

/* get average value of CDF distribution */
double avg_cdf(struct cdf_table *table)
{
    int i = 0;
    double avg = 0;
    double value, prob;

    if (!table)
        return 0;

    for (i = 0; i < table->num_entry; i++)
    {
        if (i == 0)
        {
            value = table->entries[i].value / 2;
            prob = table->entries[i].cdf;
        }
        else
        {
            value = (table->entries[i].value + table->entries[i-1].value) / 2;
            prob = table->entries[i].cdf - table->entries[i-1].cdf;
        }
        avg += (value * prob);
    }

    return avg;
}

double interpolate(double x, double x1, double y1, double x2, double y2)
{
    if (x1 == x2)
        return (y1 + y2) / 2;
    else
        return y1 + (x - x1) * (y2 - y1) / (x2 - x1);
}

/* generate a random floating point number from min to max */
double rand_range(double min, double max)
{
    return min + rand() * (max - min) / RAND_MAX;
}

/* generate a random value based on CDF distribution */
double gen_random_cdf(struct cdf_table *table)
{
    int i = 0;
    double x = rand_range(table->min_cdf, table->max_cdf);
    /* printf("%f %f %f\n", x, table->min_cdf, table->max_cdf); */

    if (!table)
        return 0;

    for (i = 0; i < table->num_entry; i++)
    {
        if (x <= table->entries[i].cdf)
        {
            if (i == 0)
                return interpolate(x, 0, 0, table->entries[i].cdf, table->entries[i].value);
            else
                return interpolate(x, table->entries[i-1].cdf, table->entries[i-1].value, table->entries[i].cdf, table->entries[i].value);
        }
    }

    return table->entries[table->num_entry-1].value;
}

#include "gen.h"

#define LINK_CAPACITY_BASE    1000000          // 1Mbps
#define BUFFER_SIZE 250                           // 250 packets

#define RED_QUEUE_MARKING 65 		        	  // 65 Packets (available only in DcTcp)


// The flow port range, each flow will be assigned a random port number within this range
#define PORT_START 10000
#define PORT_END 39000

// Adopted from the simulation from WANG PENG
// Acknowledged to https://williamcityu@bitbucket.org/williamcityu/2016-socc-simulation.git
#define PACKET_SIZE 1400

#define AVG_FILE_SIZE 300000 //0.3MB

using namespace ns3;

NS_LOG_COMPONENT_DEFINE ("CongaSimulationLarge");

enum RunMode {
    CONGA,
    CONGA_FLOW,
    CONGA_ECMP,
    ECMP
};

struct Flow {
    int src_server;
    int dst_server;
    double start_time;
    int port;
    int flowsize;
};

void split(const string& str, const string& delimiters , vector<string>& tokens)
{
    // Skip delimiters at beginning.
    string::size_type lastPos = str.find_first_not_of(delimiters, 0);
    // Find first "non-delimiter".
    string::size_type pos     = str.find_first_of(delimiters, lastPos);

    while (string::npos != pos || string::npos != lastPos)
    {
        // Found a token, add it to the vector.
        tokens.push_back(str.substr(lastPos, pos - lastPos));
        // Skip delimiters.  Note the "not_of"
        lastPos = str.find_first_not_of(delimiters, pos);
        // Find next "non-delimiter"
        pos = str.find_first_of(delimiters, lastPos);
    }
}

// Port from Traffic Generator
// Acknowledged to https://github.com/HKUST-SING/TrafficGenerator/blob/master/src/common/common.c
double poission_gen_interval(double avg_rate)
{
    if (avg_rate > 0)
        return -logf(1.0 - (double)rand() / RAND_MAX) / avg_rate;
    else
        return 0;
}

template<typename T>
T rand_range (T min, T max)
{
    return min + ((double)max - min) * rand () / RAND_MAX;
}

uint16_t install_applications (int fromLeafId, NodeContainer servers, double requestRate, struct cdf_table *cdfTable,
                               long &flowCount, long &totalFlowSize, int SERVER_COUNT, int LEAF_COUNT, double START_TIME, double END_TIME, double FLOW_LAUNCH_END_TIME, uint32_t applicationPauseThresh, uint32_t applicationPauseTime, ExpoGen expoGen, bool useCdf, std::map<uint16_t, ApplicationContainer>& portSinkMap, uint16_t port_start)
{
    NS_LOG_INFO ("Install applications:");
    uint16_t port = port_start;
    for (int i = 0; i < SERVER_COUNT; i++)
    {
        int fromServerIndex = fromLeafId * SERVER_COUNT + i;

        double startTime = START_TIME + poission_gen_interval (requestRate);
        while (startTime < FLOW_LAUNCH_END_TIME)
        {
            flowCount ++;
            port++;
            int destServerIndex = fromServerIndex;
            while (destServerIndex >= fromLeafId * SERVER_COUNT && destServerIndex < fromLeafId * SERVER_COUNT + SERVER_COUNT)
            {
                destServerIndex = rand_range (0, SERVER_COUNT * LEAF_COUNT);
            }

            Ptr<Node> destServer = servers.Get (destServerIndex);
            Ptr<Ipv4> ipv4 = destServer->GetObject<Ipv4> ();
            Ipv4InterfaceAddress destInterface = ipv4->GetAddress (1,0);
            Ipv4Address destAddress = destInterface.GetLocal ();

            BulkSendHelper source ("ns3::TcpSocketFactory", InetSocketAddress (destAddress, port));
            uint32_t flowSize = 0;
            if (useCdf) {
                flowSize = gen_random_cdf (cdfTable);
            } else {
                flowSize = expoGen.randomNumber();
            }

            totalFlowSize += flowSize;
            source.SetAttribute ("SendSize", UintegerValue (PACKET_SIZE));
            source.SetAttribute ("MaxBytes", UintegerValue(flowSize));
            // source.SetAttribute ("DelayThresh", UintegerValue (applicationPauseThresh));
            // source.SetAttribute ("DelayTime", TimeValue (MicroSeconds (applicationPauseTime)));

            // Install apps
            ApplicationContainer sourceApp = source.Install (servers.Get (fromServerIndex));
            sourceApp.Start (Seconds (startTime));
            sourceApp.Stop (Seconds (END_TIME));



            // Install packet sinks
            PacketSinkHelper sink ("ns3::TcpSocketFactory",
                                   InetSocketAddress (Ipv4Address::GetAny (), port));
            ApplicationContainer sinkApp = sink.Install (servers. Get (destServerIndex));
            sinkApp.Start (Seconds (START_TIME));
            sinkApp.Stop (Seconds (END_TIME));
            portSinkMap[port] = sinkApp;

            NS_LOG_INFO ("\tFlow from server: " << fromServerIndex << " to server: "
                         << destServerIndex << " on port: " << port << " with flow size: "
                         << flowSize << " [start time: " << startTime <<"]");


            startTime += poission_gen_interval (requestRate);
        }
    }

    return port;
}


uint16_t install_applications_from_traffic (int fromLeafId, NodeContainer servers, long &flowCount, long &totalFlowSize, int SERVER_COUNT, double START_TIME, double END_TIME, uint32_t applicationPauseThresh, uint32_t applicationPauseTime, std::map<uint16_t, ApplicationContainer>& portSinkMap, int port_start, std::vector<Flow> leaf_traffic) {
	int port = port_start;
	for (Flow f : leaf_traffic) {
		port++;
		flowCount++;
		int fromServerIndex, destServerIndex;
		//TODO make this apply to more than 2 leaf
		if (fromLeafId == 0) {
				fromServerIndex = 0 * SERVER_COUNT + f.src_server;
				destServerIndex = 1 * SERVER_COUNT + f.dst_server;	
		} else if (fromLeafId == 1) {
				fromServerIndex = 1 * SERVER_COUNT + f.src_server;
				destServerIndex = 0 * SERVER_COUNT + f.dst_server;	
		} else {
			NS_LOG_WARN("cannot use traffic file for more than 2 leafs");
			exit(1);
		}
		
		//NS_LOG_INFO("fromServerIndex=" << fromServerIndex << ", destServerIndex=" << destServerIndex);

		Ptr<Node> destServer = servers.Get (destServerIndex);
        Ptr<Ipv4> ipv4 = destServer->GetObject<Ipv4> ();
        Ipv4InterfaceAddress destInterface = ipv4->GetAddress (1,0);
        Ipv4Address destAddress = destInterface.GetLocal ();

        BulkSendHelper source ("ns3::TcpSocketFactory", InetSocketAddress (destAddress, f.port));

        totalFlowSize += f.flowsize;
        source.SetAttribute ("SendSize", UintegerValue (PACKET_SIZE));
        source.SetAttribute ("MaxBytes", UintegerValue(f.flowsize));
        // source.SetAttribute ("DelayThresh", UintegerValue (applicationPauseThresh));
        // source.SetAttribute ("DelayTime", TimeValue (MicroSeconds (applicationPauseTime)));

        // Install apps
        ApplicationContainer sourceApp = source.Install (servers.Get (fromServerIndex));
        sourceApp.Start (Seconds (f.start_time));
        sourceApp.Stop (Seconds (END_TIME));



        // Install packet sinks
        PacketSinkHelper sink ("ns3::TcpSocketFactory",
                               InetSocketAddress (Ipv4Address::GetAny (), f.port));
        ApplicationContainer sinkApp = sink.Install (servers. Get (destServerIndex));
        sinkApp.Start (Seconds (START_TIME));
        sinkApp.Stop (Seconds (END_TIME));
        portSinkMap[f.port] = sinkApp;
		
		NS_LOG_INFO ("\tFlow from server: " << f.src_server << " to server: "
		                         << f.dst_server << " on port: " << f.port << " with flow size: "
		                         << f.flowsize << " [start time: " << f.start_time <<"]");
		//NS_LOG_INFO(f.src_server << " " << f.dst_server << " " << f.start_time << " " << f.port << " " << f.flowsize);
		flowCount ++;
	}
	return port;
}

int main (int argc, char *argv[])
{
#if 1
    LogComponentEnable ("CongaSimulationLarge", LOG_LEVEL_INFO);
#endif

    // Command line parameters parsing
    std::string id = "0";
    std::string runModeStr = "Conga";
    unsigned randomSeed = 0;
    std::string cdfFileName = "";
    double load = 0.0;
    std::string transportProt = "Tcp";

    // The simulation starting and ending time
    double START_TIME = 0.0;
    double END_TIME = 0.25;

    double FLOW_LAUNCH_END_TIME = 0.1;

    uint32_t linkLatency = 10;

    bool asymCapacity = false;
    bool useCdf = false; //use CDF instead of ExpoGen for traffic Generation
    double asymReduction = 5 ; //reducing factor of link  if parameter firstLinkAsymetric is used (default is /5)

    uint32_t asymCapacityPoss = 40;  // 40 %

    int SERVER_COUNT = 8;
    int SPINE_COUNT = 4;
    int LEAF_COUNT = 4;
    int LINK_COUNT = 1;

    uint64_t spineLeafCapacity = 10;
    uint64_t leafServerCapacity = 10;

    uint32_t applicationPauseThresh = 0;
    uint32_t applicationPauseTime = 1000;

    bool enableLargeDupAck = false;

    uint32_t congaFlowletTimeout = 500;

    bool enableRandomDrop = false;
    double randomDropRate = 0.005; // 0.5%

    uint32_t blackHoleMode = 0; // When the black hole is enabled, the
    std::string blackHoleSrcAddrStr = "10.1.1.1";
    std::string blackHoleSrcMaskStr = "255.255.255.0";
    std::string blackHoleDestAddrStr = "10.1.2.0";
    std::string blackHoleDestMaskStr = "255.255.255.0";

    bool congaAwareAsym = true;
    bool firstLinkAsymetric = false;

    bool enableLargeSynRetries = false;

    bool enableLargeDataRetries = false;

    bool enableFastReConnection = false;

    ExpoGen expoGen = ExpoGen(AVG_FILE_SIZE);
    std::map<uint16_t, ApplicationContainer> portSinkMap;

    bool enableFlowFile = false;
    std::string flowFile;

    CommandLine cmd;
    cmd.AddValue ("ID", "Running ID", id);
    cmd.AddValue ("StartTime", "Start time of the simulation", START_TIME);
    cmd.AddValue ("EndTime", "End time of the simulation", END_TIME);
    cmd.AddValue ("FlowLaunchEndTime", "End time of the flow launch period", FLOW_LAUNCH_END_TIME);
    cmd.AddValue ("runMode", "Running mode of this simulation: Conga, Conga-flow, Presto, Weighted-Presto, DRB, FlowBender, ECMP, Clove, DRILL, LetFlow", runModeStr);
    cmd.AddValue ("randomSeed", "Random seed, 0 for random generated", randomSeed);
    cmd.AddValue ("cdfFileName", "File name for flow distribution", cdfFileName);
    cmd.AddValue ("useCdf", "Use CDF instead of Expogen for traffic generation", useCdf);
    cmd.AddValue ("load", "Load of the network, 0.0 - 1.0", load);
    cmd.AddValue ("transportProt", "Transport protocol to use: Tcp, DcTcp", transportProt);
    cmd.AddValue ("linkLatency", "Link latency, should be in MicroSeconds", linkLatency);

    cmd.AddValue ("asymCapacity", "Whether the capacity is asym, which means some link will have only 1/10 the capacity of others", asymCapacity);
    cmd.AddValue ("asymCapacityPoss", "The possibility that a path will have only 1/10 capacity", asymCapacityPoss);
    cmd.AddValue ("asymReduction", "link reduction factor ", asymReduction);
    cmd.AddValue ("firstLinkAsymetric", "Whether the Spine0-Leaf0's capacity is asymmetric", firstLinkAsymetric);


    cmd.AddValue ("serverCount", "The Server count", SERVER_COUNT);
    cmd.AddValue ("spineCount", "The Spine count", SPINE_COUNT);
    cmd.AddValue ("leafCount", "The Leaf count", LEAF_COUNT);
    cmd.AddValue ("linkCount", "The Link count", LINK_COUNT);

    cmd.AddValue ("spineLeafCapacity", "Spine <-> Leaf capacity in Mbps", spineLeafCapacity);
    cmd.AddValue ("leafServerCapacity", "Leaf <-> Server capacity in Mbps", leafServerCapacity);

    cmd.AddValue ("applicationPauseThresh", "How many packets can pass before we have delay, 0 for disable", applicationPauseThresh);
    cmd.AddValue ("applicationPauseTime", "The time for a delay, in MicroSeconds", applicationPauseTime);

    cmd.AddValue ("enableLargeDupAck", "Whether to set the ReTxThreshold to a very large value to mask reordering", enableLargeDupAck);

    cmd.AddValue ("congaFlowletTimeout", "Flowlet timeout in Conga", congaFlowletTimeout);

    cmd.AddValue ("enableRandomDrop", "Whether the Spine-0 to other leaves has the random drop problem", enableRandomDrop);
    cmd.AddValue ("randomDropRate", "The random drop rate when the random drop is enabled", randomDropRate);

    cmd.AddValue ("blackHoleMode", "The packet black hole mode, 0 to disable, 1 src, 2 dest, 3 src/dest pair", blackHoleMode);
    cmd.AddValue ("blackHoleSrcAddr", "The packet black hole source address", blackHoleSrcAddrStr);
    cmd.AddValue ("blackHoleSrcMask", "The packet black hole source mask", blackHoleSrcMaskStr);
    cmd.AddValue ("blackHoleDestAddr", "The packet black hole destination address", blackHoleDestAddrStr);
    cmd.AddValue ("blackHoleDestMask", "The packet black hole destination mask", blackHoleDestMaskStr);

    cmd.AddValue ("congaAwareAsym", "Whether Conga is aware of the capacity of asymmetric path capacity", congaAwareAsym);


    cmd.AddValue ("enableLargeSynRetries", "Whether the SYN packet would retry thousands of times", enableLargeSynRetries);
    cmd.AddValue ("enableFastReConnection", "Whether the SYN gap will be very small when reconnecting", enableFastReConnection);
    cmd.AddValue ("enableLargeDataRetries", "Whether the data retransmission will be more than 6 times", enableLargeDataRetries);

    cmd.AddValue ("enableFlowFile", "Use predefined flows", enableFlowFile);
    cmd.AddValue ("flowFile", "Flow file to use", flowFile);

    cmd.Parse (argc, argv);
    NS_LOG_INFO ("Spine leaf capacity" << spineLeafCapacity);
    NS_LOG_INFO ("Using CDF ? " << useCdf);
    NS_LOG_INFO ("load: " << load);
    NS_LOG_INFO ("Asym reduction factor: " << asymReduction);
    NS_LOG_INFO ("runMode is " << runModeStr);
	NS_LOG_INFO ("Using flow file ? " << enableFlowFile);


    uint64_t SPINE_LEAF_CAPACITY = spineLeafCapacity * LINK_CAPACITY_BASE;
    uint64_t LEAF_SERVER_CAPACITY = leafServerCapacity * LINK_CAPACITY_BASE;
    Time LINK_LATENCY = MicroSeconds (linkLatency);

    RunMode runMode;
    std::vector<Flow> flows[255]; //max 256 leafs
 	
    if (enableFlowFile) {
        ifstream flow_stream(flowFile);
		std::string line;
        if (flow_stream.is_open()) {
        	unsigned int leaf_index = 0;
            while (std::getline (flow_stream, line)) {
				//NS_LOG_INFO("line : " << line);
				int src, dest, port, flowsize;
				double start_time;
				if (line == "-") {
					leaf_index++;
					if (leaf_index > 255) {
						NS_LOG_WARN("Leaf limit");
						exit(1);
					}
					continue;
				} else {
					vector<std::string> tokens;
					split(line, " ", tokens);
					src = std::stoi(tokens.at(0));
					dest = std::stoi(tokens.at(1));
					start_time = std::stof(tokens.at(2));
					port = std::stoi(tokens.at(3));
					flowsize = std::stoi(tokens.at(4));	
				}
				
            	//NS_LOG_INFO("line, src =" << src << ", dest=" << dest << ", start_time=" << start_time << ", port=" << port << ", flowsize=" << flowsize);
            	
            	
            	flows[leaf_index].push_back({src, dest, start_time, port, flowsize});	
                
            }
            flow_stream.close();
        }

        else {
        	cout << "Unable to open flowfile";
        	exit(1);
        }
    }

    if (runModeStr.compare ("Conga") == 0)
    {
        runMode = CONGA;
    }
    else if (runModeStr.compare ("Conga-flow") == 0)
    {
        runMode = CONGA_FLOW;
    }
    else if (runModeStr.compare ("Conga-ECMP") == 0)
    {
        runMode = CONGA_ECMP;
    }
    else if (runModeStr.compare ("ECMP") == 0)
    {
        runMode = ECMP;
    }
    else
    {
        NS_LOG_ERROR ("The running mode should be Conga, Conga-flow, Conga-ECMP and ECMP");
        return 0;
    }

    if (load < 0.0 || load >= 1.0)
    {
        NS_LOG_ERROR ("The network load should within 0.0 and 1.0");
        return 0;
    }

    if (transportProt.compare ("DcTcp") == 0)
    {
        NS_LOG_INFO ("Enabling DcTcp");
        Config::SetDefault ("ns3::RedQueueDisc::Mode", StringValue ("QUEUE_MODE_BYTES"));
        Config::SetDefault ("ns3::RedQueueDisc::MeanPktSize", UintegerValue (PACKET_SIZE));
        Config::SetDefault ("ns3::RedQueueDisc::QueueLimit", UintegerValue (BUFFER_SIZE * PACKET_SIZE));
        //Config::SetDefault ("ns3::QueueDisc::Quota", UintegerValue (BUFFER_SIZE));
        Config::SetDefault ("ns3::RedQueueDisc::Gentle", BooleanValue (false));
    }

    NS_LOG_INFO ("Config parameters (MOD)");
    Config::SetDefault ("ns3::TcpSocket::SegmentSize", UintegerValue(PACKET_SIZE));
    Config::SetDefault ("ns3::TcpSocket::DelAckCount", UintegerValue (0));

    // if (enableFastReConnection)
    // {
    //     Config::SetDefault ("ns3::TcpSocket::ConnTimeout", TimeValue (MicroSeconds (40)));
    // }
    // else
    // {
    //     Config::SetDefault ("ns3::TcpSocket::ConnTimeout", TimeValue (MilliSeconds (40))); // THIS LIGNE IS A PROBLEM
    //}

    //** YAHOO
    std::string tcpTypeId = "TcpNewReno";
    Config::SetDefault("ns3::TcpL4Protocol::SocketType", StringValue("ns3::" + tcpTypeId));
    //** END YAHOO

    Config::SetDefault ("ns3::TcpSocket::InitialCwnd", UintegerValue (10));
    //Config::SetDefault ("ns3::TcpSocketBase::MinRto", TimeValue (MilliSeconds (5)));
    //Config::SetDefault ("ns3::TcpSocketBase::MinRto", TimeValue (Seconds (2)));
    Config::SetDefault ("ns3::TcpSocketBase::MinRto", TimeValue (Seconds (0.5)));
    //Config::SetDefault ("ns3::TcpSocketBase::ClockGranularity", TimeValue (MicroSeconds (100)));

    //** YAHOO
    // Config::SetDefault ("ns3::RttEstimator::InitialEstimation", TimeValue (MicroSeconds (80))); //test 3
    //** END YAHOO

    Config::SetDefault ("ns3::TcpSocket::SndBufSize", UintegerValue (4194304));

    Config::SetDefault ("ns3::TcpSocket::RcvBufSize", UintegerValue (6291456));
    //Config::SetDefault ("ns3::TcpSocket::SndBufSize", UintegerValue (160000000));
    //Config::SetDefault ("ns3::TcpSocket::RcvBufSize", UintegerValue (160000000));

    if (enableLargeDupAck)
    {
        Config::SetDefault ("ns3::TcpSocketBase::ReTxThreshold", UintegerValue (1000));
    }

    if (enableLargeSynRetries)
    {
        Config::SetDefault ("ns3::TcpSocket::ConnCount", UintegerValue (10000));
    }

    if (enableLargeDataRetries)
    {
        Config::SetDefault ("ns3::TcpSocket::DataRetries", UintegerValue (10000));
    }

    NodeContainer spines;
    spines.Create (SPINE_COUNT);
    NodeContainer leaves;
    leaves.Create (LEAF_COUNT);
    NodeContainer servers;
    servers.Create (SERVER_COUNT * LEAF_COUNT);

    NS_LOG_INFO ("Install Internet stacks");
    InternetStackHelper internet;
    Ipv4StaticRoutingHelper staticRoutingHelper;
    Ipv4CongaRoutingHelper congaRoutingHelper;
    Ipv4GlobalRoutingHelper globalRoutingHelper;

    if (runMode == CONGA || runMode == CONGA_FLOW || runMode == CONGA_ECMP)
    {
        internet.SetRoutingHelper (staticRoutingHelper);
        internet.Install (servers);

        internet.SetRoutingHelper (congaRoutingHelper);
        internet.Install (spines);
        internet.Install (leaves);
    }
    else if (runMode == ECMP)
    {
        internet.SetRoutingHelper (globalRoutingHelper);
        Config::SetDefault ("ns3::Ipv4GlobalRouting::PerflowEcmpRouting", BooleanValue(true));

        internet.Install (servers);
        internet.Install (spines);
        internet.Install (leaves);
    }


    NS_LOG_INFO ("Install channels and assign addresses");

    PointToPointHelper p2p;
    Ipv4AddressHelper ipv4;

    TrafficControlHelper tc;
    if (transportProt.compare ("DcTcp") == 0)
    {
        tc.SetRootQueueDisc ("ns3::RedQueueDisc", "MinTh", DoubleValue (RED_QUEUE_MARKING * PACKET_SIZE),
                             "MaxTh", DoubleValue (RED_QUEUE_MARKING * PACKET_SIZE));
    }

    NS_LOG_INFO ("Configuring servers");
    
    // Setting servers
    p2p.SetDeviceAttribute ("DataRate", DataRateValue (DataRate (LEAF_SERVER_CAPACITY)));
    p2p.SetChannelAttribute ("Delay", TimeValue(LINK_LATENCY));
    if (transportProt.compare ("Tcp") == 0)
    {
        //p2p.SetQueue ("ns3::DropTailQueue", "MaxPackets", UintegerValue (BUFFER_SIZE));
        p2p.SetQueue("ns3::DropTailQueue", "MaxSize", QueueSizeValue(QueueSize("250p")));
    }
    else
    {
        //p2p.SetQueue ("ns3::DropTailQueue", "MaxPackets", UintegerValue (10));
        p2p.SetQueue("ns3::DropTailQueue", "MaxSize", QueueSizeValue(QueueSize("10p")));
    }
    
    ipv4.SetBase ("10.1.0.0", "255.255.255.0");
    
    std::vector<Ipv4Address> leafNetworks (LEAF_COUNT);

    std::vector<Ipv4Address> serverAddresses (SERVER_COUNT * LEAF_COUNT);

    std::map<std::pair<int, int>, uint32_t> leafToSpinePath;
    std::map<std::pair<int, int>, uint32_t> spineToLeafPath;

    for (int i = 0; i < LEAF_COUNT; i++)
    {
        Ipv4Address network = ipv4.NewNetwork ();

        leafNetworks[i] = network;
        if (runMode == CONGA) {
            std::string loggingName = "Leaf_" + std::to_string(i);
            congaRoutingHelper.GetCongaRouting (leaves.Get (i)->GetObject<Ipv4> ())->SetLoggingName(loggingName);
            congaRoutingHelper.GetCongaRouting (leaves.Get (i)->GetObject<Ipv4> ())->EnableLogging();
        }
        for (int j = 0; j < SERVER_COUNT; j++)
        {
            int serverIndex = i * SERVER_COUNT + j;
            NodeContainer nodeContainer = NodeContainer (leaves.Get (i), servers.Get (serverIndex));
            NetDeviceContainer netDeviceContainer = p2p.Install (nodeContainer);

            if (transportProt.compare ("DcTcp") == 0)
            {
                NS_LOG_INFO ("Install RED Queue for leaf: " << i << " and server: " << j);
                tc.Install (netDeviceContainer);
            }
            Ipv4InterfaceContainer interfaceContainer = ipv4.Assign (netDeviceContainer);

            NS_LOG_INFO ("Leaf - " << i << " is connected to Server - " << j << " with address "
                         << interfaceContainer.GetAddress(0) << " <-> " << interfaceContainer.GetAddress (1)
                         << " with port " << netDeviceContainer.Get (0)->GetIfIndex () << " <-> " << netDeviceContainer.Get (1)->GetIfIndex ());

            serverAddresses [serverIndex] = interfaceContainer.GetAddress (1);
            // ### The following will lead to incoherent results -- bug?
            // if (transportProt.compare ("Tcp") == 0)
            // {
            //     tc.Uninstall (netDeviceContainer);
            // }

            if (runMode == CONGA || runMode == CONGA_FLOW || runMode == CONGA_ECMP)
            {
                // All servers just forward the packet to leaf switch
                staticRoutingHelper.GetStaticRouting (servers.Get (serverIndex)->GetObject<Ipv4> ())->
                AddNetworkRouteTo (Ipv4Address ("0.0.0.0"),
                                   Ipv4Mask ("0.0.0.0"),
                                   netDeviceContainer.Get (1)->GetIfIndex ());
                // Conga leaf switches forward the packet to the correct servers
                congaRoutingHelper.GetCongaRouting (leaves.Get (i)->GetObject<Ipv4> ())->
                AddRoute (interfaceContainer.GetAddress (1),
                          Ipv4Mask("255.255.255.255"),
                          netDeviceContainer.Get (0)->GetIfIndex ());
                 
                for (int k = 0; k < LEAF_COUNT; k++)
                {
                    congaRoutingHelper.GetCongaRouting (leaves.Get (k)->GetObject<Ipv4> ())->
                    AddAddressToLeafIdMap (interfaceContainer.GetAddress (1), i);
                }
            }

        }
    }

    NS_LOG_INFO ("Configuring switches");
    // Setting up switches
    p2p.SetDeviceAttribute ("DataRate", DataRateValue (DataRate (SPINE_LEAF_CAPACITY)));
    std::set<std::pair<uint32_t, uint32_t> > asymLink; // set< (A, B) > Leaf A -> Spine B is asymmetric

    for (int i = 0; i < LEAF_COUNT; i++)
    {
        if (runMode == CONGA || runMode == CONGA_FLOW || runMode == CONGA_ECMP)
        {
            Ptr<Ipv4CongaRouting> congaLeaf = congaRoutingHelper.GetCongaRouting (leaves.Get (i)->GetObject<Ipv4> ());
            congaLeaf->SetLeafId (i);
            congaLeaf->SetTDre (MicroSeconds (30));
            congaLeaf->SetAlpha (0.2);
            congaLeaf->SetLinkCapacity(DataRate(SPINE_LEAF_CAPACITY));
            if (runMode == CONGA)
            {
                congaLeaf->SetFlowletTimeout (MicroSeconds (congaFlowletTimeout));
            }
            if (runMode == CONGA_FLOW)
            {
                congaLeaf->SetFlowletTimeout (MilliSeconds (13));
            }
            if (runMode == CONGA_ECMP)
            {
                congaLeaf->EnableEcmpMode ();
            }
        }

        for (int j = 0; j < SPINE_COUNT; j++)
        {

            for (int l = 0; l < LINK_COUNT; l++)
            {
                bool isAsymCapacity = false;

                if (asymCapacity && static_cast<uint32_t> (rand () % 100) < asymCapacityPoss)
                {
                    isAsymCapacity = true;
                }

                // in case we have two links from leaf0 - spine0 the number of link between these two will we reduced to 1 if there is an asymetric link
                if (firstLinkAsymetric && i == 0 && j == 0 && l == 1  && LINK_COUNT == 2) {
                    NS_LOG_INFO("Removing this link");
                    continue;
                }

                if (firstLinkAsymetric && i == 0 && j == 0)
                {
                    isAsymCapacity = true;
                }

                // TODO
                uint64_t spineLeafCapacity = SPINE_LEAF_CAPACITY;

                if (isAsymCapacity)
                {
                    NS_LOG_INFO("Asym capacity, new capacity = " << SPINE_LEAF_CAPACITY << "/" << asymReduction);
                    spineLeafCapacity = SPINE_LEAF_CAPACITY / asymReduction;
                    asymLink.insert (std::make_pair (i, j));
                    asymLink.insert (std::make_pair (j, i));
                }

                p2p.SetDeviceAttribute ("DataRate", DataRateValue (DataRate (spineLeafCapacity)));
                ipv4.NewNetwork ();
                
                NodeContainer nodeContainer = NodeContainer (leaves.Get (i), spines.Get (j));
                NetDeviceContainer netDeviceContainer = p2p.Install (nodeContainer);
                if (transportProt.compare ("DcTcp") == 0)
                {
                    NS_LOG_INFO ("Install RED Queue for leaf: " << i << " and spine: " << j);
                    if (enableRandomDrop)
                    {
                        if (j == 0)
                        {
                            Config::SetDefault ("ns3::RedQueueDisc::DropRate", DoubleValue (0.0));
                            tc.Install (netDeviceContainer.Get (0)); // Leaf to Spine Queue
                            Config::SetDefault ("ns3::RedQueueDisc::DropRate", DoubleValue (randomDropRate));
                            tc.Install (netDeviceContainer.Get (1)); // Spine to Leaf Queue
                        }
                        else
                        {
                            Config::SetDefault ("ns3::RedQueueDisc::DropRate", DoubleValue (0.0));
                            tc.Install (netDeviceContainer);
                        }
                    }
                    // else if (blackHoleMode != 0)
                    // {
                    //     if (j == 0)
                    //     {
                    //         Config::SetDefault ("ns3::RedQueueDisc::BlackHole", UintegerValue (0));
                    //         tc.Install (netDeviceContainer.Get (0)); // Leaf to Spine Queue
                    //         Config::SetDefault ("ns3::RedQueueDisc::BlackHole", UintegerValue (blackHoleMode));
                    //         tc.Install (netDeviceContainer.Get (1)); // Spine to Leaf Queue
                    //         Ptr<TrafficControlLayer> tc = netDeviceContainer.Get (1)->GetNode ()->GetObject<TrafficControlLayer> ();
                    //         Ptr<QueueDisc> queueDisc = tc->GetRootQueueDiscOnDevice (netDeviceContainer.Get (1));
                    //         Ptr<RedQueueDisc> redQueueDisc = DynamicCast<RedQueueDisc> (queueDisc);
                    //         redQueueDisc->SetBlackHoleSrc (blackHoleSrcAddr, blackHoleSrcMask);
                    //         redQueueDisc->SetBlackHoleDest (blackHoleDestAddr, blackHoleDestMask);
                    //     }
                    //     else
                    //     {
                    //         Config::SetDefault ("ns3::RedQueueDisc::BlackHole", UintegerValue (0));
                    //         tc.Install (netDeviceContainer);
                    //     }
                    // }
                    else
                    {
                        tc.Install (netDeviceContainer);
                    }
                }
                Ipv4InterfaceContainer ipv4InterfaceContainer = ipv4.Assign (netDeviceContainer);
                NS_LOG_INFO ("Leaf - " << i << " is connected to Spine - " << j << " with address "
                             << ipv4InterfaceContainer.GetAddress(0) << " <-> " << ipv4InterfaceContainer.GetAddress (1)
                             << " with port " << netDeviceContainer.Get (0)->GetIfIndex () << " <-> " << netDeviceContainer.Get (1)->GetIfIndex ()
                             << " with data rate " << spineLeafCapacity);


                // ### The following will lead to incoherent results -- bug?
                // if (transportProt.compare ("Tcp") == 0)
                // {
                //     tc.Uninstall (netDeviceContainer);
                // }

                if (runMode == CONGA || runMode == CONGA_FLOW || runMode == CONGA_ECMP)
                {
                    // For each conga leaf switch, routing entry to route the packet to OTHER leaves should be added
                    for (int k = 0; k < LEAF_COUNT; k++)
                    {
                        if (k != i)
                        {
                            congaRoutingHelper.GetCongaRouting (leaves.Get (i)->GetObject<Ipv4> ())->
                                                                AddRoute (leafNetworks[k],
                                                                Ipv4Mask("255.255.255.0"),
                                                                netDeviceContainer.Get (0)->GetIfIndex ());
                        }
                    }

                    // For each conga spine switch, routing entry to THIS leaf switch should be added
                    Ptr<Ipv4CongaRouting> congaSpine = congaRoutingHelper.GetCongaRouting (spines.Get (j)->GetObject<Ipv4> ());
                    congaSpine->SetTDre (MicroSeconds (30));
                    congaSpine->SetAlpha (0.2);
                    congaSpine->SetLinkCapacity(DataRate(SPINE_LEAF_CAPACITY));

                    if (runMode == CONGA_ECMP)
                    {
                        congaSpine->EnableEcmpMode ();
                    }

                    congaSpine->AddRoute (leafNetworks[i],
                                          Ipv4Mask("255.255.255.0"),
                                          netDeviceContainer.Get (1)->GetIfIndex ());

                    if (isAsymCapacity)
                    {
                        uint64_t congaAwareCapacity = congaAwareAsym ? spineLeafCapacity : SPINE_LEAF_CAPACITY;
                        Ptr<Ipv4CongaRouting> congaLeaf = congaRoutingHelper.GetCongaRouting (leaves.Get (i)->GetObject<Ipv4> ());
                        congaLeaf->SetLinkCapacity (netDeviceContainer.Get (0)->GetIfIndex (), DataRate (congaAwareCapacity));
                        NS_LOG_INFO ("Reducing Link Capacity of Conga Leaf: " << i << " with port: " << netDeviceContainer.Get (0)->GetIfIndex ());
                        congaSpine->SetLinkCapacity(netDeviceContainer.Get (1)->GetIfIndex (), DataRate (congaAwareCapacity));
                        NS_LOG_INFO ("Reducing Link Capacity of Conga Spine: " << j << " with port: " << netDeviceContainer.Get (1)->GetIfIndex ());
                    }
                }
            }
        }
    }

    if (runMode == ECMP)
    {
        NS_LOG_INFO ("Populate global routing tables");
        Ipv4GlobalRoutingHelper::PopulateRoutingTables ();
    }

    double oversubRatio = static_cast<double>(SERVER_COUNT * LEAF_SERVER_CAPACITY) / (SPINE_LEAF_CAPACITY * SPINE_COUNT * LINK_COUNT);
    NS_LOG_INFO ("Over-subscription ratio: " << oversubRatio);

    NS_LOG_INFO ("Initialize CDF table");
    struct cdf_table* cdfTable = new cdf_table ();
    if (!useCdf) {
	init_cdf (cdfTable);
	load_cdf (cdfTable, cdfFileName.c_str ());
    }

    NS_LOG_INFO ("Calculating request rate");
    double requestRate = load * LEAF_SERVER_CAPACITY * SERVER_COUNT / oversubRatio / (8 * AVG_FILE_SIZE) / SERVER_COUNT;
    NS_LOG_INFO ("Average request rate: " << requestRate << " per second");

    NS_LOG_INFO ("Initialize random seed: " << randomSeed);
    if (randomSeed == 0)
    {
        srand ((unsigned)time (NULL));
    }
    else
    {
        srand (randomSeed);
    }

    NS_LOG_INFO ("Create applications");

    long flowCount = 0;
    long totalFlowSize = 0;
	int port_s = PORT_START;
	NS_LOG_INFO("port start : " << port_s);
    for (int fromLeafId = 0; fromLeafId < LEAF_COUNT; fromLeafId ++)
    {
    	if (enableFlowFile) {
    		port_s += install_applications_from_traffic(fromLeafId, servers, flowCount, totalFlowSize, SERVER_COUNT, START_TIME, END_TIME, applicationPauseThresh, applicationPauseTime, portSinkMap, port_s, flows[fromLeafId]);
    		
    	} else {
    		port_s += install_applications(fromLeafId, servers, requestRate, cdfTable, flowCount, totalFlowSize, SERVER_COUNT, LEAF_COUNT, START_TIME, END_TIME, FLOW_LAUNCH_END_TIME, applicationPauseThresh, applicationPauseTime, expoGen, useCdf, portSinkMap, port_s);	
    	}
    	NS_LOG_INFO("port after call leaf " << fromLeafId << " : " << port_s);
        
    }

    NS_LOG_INFO ("Total flow: " << flowCount);

    NS_LOG_INFO ("Actual average flow size: " << static_cast<double> (totalFlowSize) / flowCount);

    NS_LOG_INFO ("Enabling flow monitor");
    
    Ptr<FlowMonitor> flowMonitor;
    FlowMonitorHelper flowHelper;
    flowMonitor = flowHelper.InstallAll();

    NS_LOG_INFO ("Enabling link monitor");
    // p2p.EnablePcap(runModeStr + "_servers", servers, true);
    // p2p.EnablePcap(runModeStr + "_leafs", leaves, true);
    // p2p.EnablePcap(runModeStr + "_spines", spines, true);
    Ptr<LinkMonitor> linkMonitor = Create<LinkMonitor> ();
    for (int i = 0; i < SPINE_COUNT; i++)
    {
        std::stringstream name;
        name << "Spine " << i;
        Ptr<Ipv4LinkProbe> spineLinkProbe = Create<Ipv4LinkProbe> (spines.Get (i), linkMonitor);
        spineLinkProbe->SetProbeName (name.str ());
        spineLinkProbe->SetCheckTime (Seconds (0.01));
        spineLinkProbe->SetDataRateAll (DataRate (SPINE_LEAF_CAPACITY));
    }
    for (int i = 0; i < LEAF_COUNT; i++)
    {
        std::stringstream name;
        name << "Leaf " << i;
        Ptr<Ipv4LinkProbe> leafLinkProbe = Create<Ipv4LinkProbe> (leaves.Get (i), linkMonitor);
        leafLinkProbe->SetProbeName (name.str ());
        leafLinkProbe->SetCheckTime (Seconds (0.01));
        leafLinkProbe->SetDataRateAll (DataRate (SPINE_LEAF_CAPACITY));
    }

    linkMonitor->Start (Seconds (START_TIME));
    linkMonitor->Stop (Seconds (END_TIME));

    flowMonitor->CheckForLostPackets ();
    Ptr<Ipv4FlowClassifier> classifier = DynamicCast<Ipv4FlowClassifier> (flowHelper.GetClassifier ());



    std::stringstream flowMonitorFilename;
    std::stringstream linkMonitorFilename;

    flowMonitorFilename << id << "-1-large-load-" << LEAF_COUNT << "X" << SPINE_COUNT << "-" << load << "-"  << transportProt <<"-";
    linkMonitorFilename << id << "-1-large-load-" << LEAF_COUNT << "X" << SPINE_COUNT << "-" << load << "-"  << transportProt <<"-";

    if (runMode == CONGA)
    {
        flowMonitorFilename << "conga-simulation-" << congaFlowletTimeout << "-";
        linkMonitorFilename << "conga-simulation-" << congaFlowletTimeout << "-";
    }
    else if (runMode == CONGA_FLOW)
    {
        flowMonitorFilename << "conga-flow-simulation-";
        linkMonitorFilename << "conga-flow-simulation-";
    }
    else if (runMode == CONGA_ECMP)
    {
        flowMonitorFilename << "conga-ecmp-simulation-" << congaFlowletTimeout << "-";
        linkMonitorFilename << "conga-ecmp-simulation-" << congaFlowletTimeout << "-";
    }
    else if (runMode == ECMP)
    {
        flowMonitorFilename << "ecmp-simulation-";
        linkMonitorFilename << "ecmp-simulation-";
    }

    flowMonitorFilename << randomSeed << "-";
    linkMonitorFilename << randomSeed << "-";

    if (asymCapacity)
    {
        flowMonitorFilename << "capacity-asym-";
        linkMonitorFilename << "capacity-asym-";
    }

    if (firstLinkAsymetric)
    {
        flowMonitorFilename << "capacity-asym2-";
        linkMonitorFilename << "capacity-asym2-";
    }

    if (applicationPauseThresh > 0)
    {
        flowMonitorFilename << "p" << applicationPauseThresh << "-" << applicationPauseTime << "-";
        linkMonitorFilename << "p" << applicationPauseThresh << "-" << applicationPauseTime << "-";
    }

    if (enableRandomDrop)
    {
        flowMonitorFilename << "random-drop-" << randomDropRate << "-";
        linkMonitorFilename << "random-drop-" << randomDropRate << "-";
    }

    if (blackHoleMode != 0)
    {
        flowMonitorFilename << "black-hole-" << blackHoleMode << "-";
        linkMonitorFilename << "black-hole-" << blackHoleMode << "-";
    }


    flowMonitorFilename << "b" << BUFFER_SIZE << ".xml";
    linkMonitorFilename << "b" << BUFFER_SIZE << "-link-utility.out";

    NS_LOG_INFO ("Start simulation");
    Simulator::Stop (Seconds (END_TIME));
    Simulator::Run ();
    std::map<FlowId, FlowMonitor::FlowStats> stats = flowMonitor->GetFlowStats ();

    NS_LOG_UNCOND("------ FLOW RESULTS ------");
    int num_flow = stats.size()/2;
    NS_LOG_UNCOND("Flow number: " << num_flow);
    double sum_throughput = 0;
    double sum_duration = 0;
    double sum_pondered_throughput = 0;
    double sum_size = 0;

    for (std::map<FlowId, FlowMonitor::FlowStats>::const_iterator iter = stats.begin (); iter != stats.end (); ++iter) {
        Ipv4FlowClassifier::FiveTuple t = classifier->FindFlow (iter->first);
        if (t.destinationPort <= 39000) { //only what is sent , not sent back
          NS_LOG_UNCOND("Flow ID: " << iter->first << " Src Addr " << t.sourceAddress << " Dst Addr " << t.destinationAddress);
          NS_LOG_UNCOND("Tx Packets = " << iter->second.txPackets);
          NS_LOG_UNCOND("Rx Packets = " << iter->second.rxPackets);
          NS_LOG_UNCOND("Lost Packets = " << iter->second.lostPackets);
          NS_LOG_UNCOND("Dropped Packets = " << std::accumulate(iter->second.packetsDropped.begin(), iter->second.packetsDropped.end(),0));
          NS_LOG_UNCOND("Dropped Bytes = " << std::accumulate(iter->second.bytesDropped.begin(), iter->second.bytesDropped.end(),0));
          NS_LOG_UNCOND("Start Tx: " << iter->second.timeFirstTxPacket.GetSeconds() << " Last Tx: " << iter->second.timeLastTxPacket.GetSeconds());
          NS_LOG_UNCOND("Start Rx: " << iter->second.timeFirstRxPacket.GetSeconds() << " Last Rx: " << iter->second.timeLastRxPacket.GetSeconds());
          NS_LOG_UNCOND("Start Time: " << iter->second.timeFirstTxPacket.GetSeconds() << " Time: " << iter->second.timeLastRxPacket.GetSeconds()-iter->second.timeFirstTxPacket.GetSeconds());
          NS_LOG_UNCOND("Total Size rx=" << iter->second.rxBytes << ", tx=" << iter->second.txBytes);
          // in bits
          double throughput = iter->second.rxBytes * 8.0 / (iter->second.timeLastRxPacket.GetSeconds()-iter->second.timeFirstTxPacket.GetSeconds());
          NS_LOG_UNCOND("Throughput: " << throughput / 1024  << " Kbps");
          sum_duration += iter->second.timeLastRxPacket.GetSeconds()-iter->second.timeFirstTxPacket.GetSeconds();
          sum_throughput += throughput;
          sum_pondered_throughput += throughput * iter->second.rxBytes;
          sum_size += iter->second.rxBytes;

          Ptr<PacketSink> sink = DynamicCast<PacketSink> (portSinkMap[t.destinationPort].Get (0));
          NS_LOG_UNCOND("Total Bytes Received from sink: " << sink->GetTotalRx ());
        }
    }

    NS_LOG_UNCOND("mean throughput = " << sum_throughput / num_flow);
    NS_LOG_UNCOND("pondered mean throughput = " << sum_pondered_throughput / sum_size);
    NS_LOG_UNCOND("mean duration = " << sum_duration / num_flow);

    flowMonitor->SerializeToXmlFile(flowMonitorFilename.str (), true, true);
    linkMonitor->OutputToFile (linkMonitorFilename.str (), &LinkMonitor::DefaultFormat);

    Simulator::Destroy ();
    free_cdf (cdfTable);
    NS_LOG_INFO ("Stop simulation");
}
