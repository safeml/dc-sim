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
#include "ns3/random-variable-stream.h"
#include "ns3/opengym-module.h"
#include "./mygym.h"
#include <vector>
#include <map>
#include <utility>
#include <set>
#include <numeric>
#include <iostream>
#include <fstream>
#include <string>
#include <algorithm>
#include <iomanip>

//#include "gen.h"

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

using namespace std;
using namespace ns3;

Ipv4CongaRoutingHelper congaRoutingHelper; // Global definition XX TODO
// flow port -> (source leaf, destination leaf), filled where flows are installed; passed to MyGymEnv for per-pair rewards
std::map<uint16_t, std::pair<uint32_t, uint32_t>> portLeafPairMap;

NS_LOG_COMPONENT_DEFINE ("CongaSimulationLarge");

enum RunMode {
    CONGA,
    CONGA_FLOW,
    CONGA_ECMP,
    ECMP,
    DRL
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
//double poission_gen_interval(double avg_rate)
//{
//    if (avg_rate > 0)
//        return -logf(1.0 - (double)rand() / RAND_MAX) / avg_rate;
//    else
//        return 0;
//}

template<typename T>
T rand_range (T min, T max)
{
    return min + ((double)max - min) * rand () / RAND_MAX;
}

uint16_t install_applications (int fromLeafId, NodeContainer servers, /*double requestRate,*/
                               long &flowCount, long &totalFlowSize, int SERVER_COUNT, int LEAF_COUNT, double START_TIME, double END_TIME, double FLOW_LAUNCH_END_TIME, uint32_t applicationPauseThresh, uint32_t applicationPauseTime, Ptr<ExponentialRandomVariable> filesizeVariable, Ptr<ExponentialRandomVariable> interarrivalVariable /*ExpoGen expoGen*/, std::map<uint16_t, ApplicationContainer>& portSinkMap, uint16_t port_start, std::map<uint16_t, uint32_t>& portFlowSizeMap,
double& lastScheduledFlowStartTime/*, std::ofstream &flowFile*/)
{
    NS_LOG_INFO ("Install applications:");
    uint16_t port = port_start;
    for (int i = 0; i < SERVER_COUNT; i++)
    {
        int fromServerIndex = fromLeafId * SERVER_COUNT + i;

        //double startTime = START_TIME + poission_gen_interval (requestRate);
	double interTime = interarrivalVariable->GetValue();
	double startTime = START_TIME + interTime;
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

            //flowSize = expoGen.randomNumber();
	        flowSize = filesizeVariable->GetValue();

            // ----------------------- Write file -----------------------
            // flowFile << fromServerIndex /*i*/ << " "
            //             << destServerIndex /*(destServerIndex % SERVER_COUNT)*/ << " "
            //             << startTime << " "
            //             << port << " "
            //             << flowSize << std::endl;
            // ----------------------------------------------------------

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

            portFlowSizeMap[port] = flowSize;
            portLeafPairMap[port] = std::make_pair((uint32_t) fromLeafId, (uint32_t) (destServerIndex / SERVER_COUNT));
            lastScheduledFlowStartTime = std::max(lastScheduledFlowStartTime, startTime);

            // NS_LOG_INFO ("\tFlow from server: " << fromServerIndex << " to server: "
            //              << destServerIndex << " on port: " << port << " with flow size: "
            //              << flowSize << " [start time: " << startTime <<"]");


            //startTime += poission_gen_interval (requestRate);
	    startTime += interarrivalVariable->GetValue();
        }
    }

    return port;
}


uint16_t install_applications_from_traffic (int fromLeafId, NodeContainer servers, long &flowCount, long &totalFlowSize, int SERVER_COUNT, double START_TIME, double END_TIME, uint32_t applicationPauseThresh, uint32_t applicationPauseTime, std::map<uint16_t, ApplicationContainer>& portSinkMap, int port_start, std::vector<Flow> leaf_traffic, std::map<uint16_t, uint32_t>& portFlowSizeMap,
double& lastScheduledFlowStartTime) {
	int port = port_start;
	for (Flow f : leaf_traffic) {
		port++;
		// flowCount++;
		int fromServerIndex, destServerIndex;
        fromServerIndex = f.src_server;
		destServerIndex = f.dst_server;
		//TODO make this apply to more than 2 leaf
		// if (fromLeafId == 0) {
		// 		fromServerIndex = 0 * SERVER_COUNT + f.src_server;
		// 		destServerIndex = 1 * SERVER_COUNT + f.dst_server;	
		// } else if (fromLeafId == 1) {
		// 		fromServerIndex = 1 * SERVER_COUNT + f.src_server;
		// 		destServerIndex = 0 * SERVER_COUNT + f.dst_server;	
		// } else {
		// 	NS_LOG_WARN("cannot use traffic file for more than 2 leafs");
		// 	exit(1);
		// }
		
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

        portFlowSizeMap[f.port] = f.flowsize;
        portLeafPairMap[f.port] = std::make_pair((uint32_t) (fromServerIndex / SERVER_COUNT), (uint32_t) (destServerIndex / SERVER_COUNT));
        lastScheduledFlowStartTime = std::max(lastScheduledFlowStartTime, f.start_time);
		
		// NS_LOG_INFO ("\tFlow from server: " << f.src_server << " to server: "
		//                          << f.dst_server << " on port: " << f.port << " with flow size: "
		//                          << f.flowsize << " [start time: " << f.start_time <<"]");
		//NS_LOG_INFO(f.src_server << " " << f.dst_server << " " << f.start_time << " " << f.port << " " << f.flowsize);
		flowCount ++;
	}
	return port;
}

int main (int argc, char *argv[])
{
#if 1
    LogComponentEnable ("CongaSimulationLarge", LOG_LEVEL_INFO);
    LogComponentEnable ("MyGymEnv", LOG_LEVEL_INFO);
    // LogComponentEnable ("Ipv4CongaRouting", LOG_LEVEL_INFO);
    // LogComponentEnable ("Ipv4CongaRoutingHelper", LOG_LEVEL_INFO);
#endif
    
    // Set the seed and run number for reproducibility
    // RngSeedManager::SetSeed (simSeed);  // Set seed to 1
    // RngSeedManager::SetRun (randomSeed + 1);   // Set run number to 1

    Ptr<ExponentialRandomVariable> filesizeVariable = CreateObject<ExponentialRandomVariable> ();
    filesizeVariable->SetAttribute ("Mean", DoubleValue (AVG_FILE_SIZE));

    // Command line parameters parsing
    std::string id = "0";
    std::string runModeStr = "DRL";
    unsigned randomSeed = 0;
    // unsigned randomSeed = 0;
    double load = 0.5; //changing it to 0.2 as the defautl value
    
    



    std::string transportProt = "Tcp";

    // The simulation starting and ending time
    double START_TIME = 0.0;
    double END_TIME = 60.0; // for 0.5 load 60s should give enough time for all flows to finish 

    double FLOW_LAUNCH_END_TIME = 35.0;

    uint32_t linkLatency = 10;

    bool asymCapacity = false;
    double asymReduction = 2 ; //reducing factor of link  if parameter firstLinkAsymetric is used (default is /5)

    uint32_t asymCapacityPoss = 40;  // 40 %

    int SERVER_COUNT = 8;
    int SPINE_COUNT = 4;
    int LEAF_COUNT = 4;
    int LINK_COUNT = 1;

    uint64_t spineLeafCapacity = 10;
    uint64_t leafServerCapacity = 5;

    uint32_t applicationPauseThresh = 0;
    uint32_t applicationPauseTime = 1000;

    bool enableLargeDupAck = false;
    bool writePcap = false;

    uint32_t congaFlowletTimeout = 50000; // 50 ms; 60000000 (60 s) gives one flowlet per flow

    bool enableRandomDrop = false;
    double randomDropRate = 0.005; // 0.5%

    bool congaAwareAsym = true;
    bool firstLinkAsymetric = true;

    bool enableLargeSynRetries = false;

    bool enableLargeDataRetries = false;

    bool enableFastReConnection = false;

    //ExpoGen expoGen = ExpoGen(AVG_FILE_SIZE);
    std::map<uint16_t, ApplicationContainer> portSinkMap;

    std::map<uint16_t, uint32_t> portFlowSizeMap;
    double lastScheduledFlowStartTime = START_TIME;

    bool enableFlowFile = false;
    bool writeFlowXml = false; // FlowMonitor XML and link-monitor files, about 30 MB per run
    bool queueObsAvg = false;  // DRL: report queue depths averaged over the step (sampled every 10 ms) instead of a snapshot
    bool criticExtras = true;  // DRL: append [load, unfinished flows/100] to the observation, for the critic only
    bool perDestAction = false; // DRL: one split per (source, destination) leaf pair (L(L-1)S values, 48 at 4x4) instead of per source leaf (LS, 16)
    double minLoad = 0.4;      // training traffic (no trace): load drawn uniformly in [minLoad, maxLoad] per episode
    double maxLoad = 0.6;

    //ns3gym params
    uint32_t openGymPort = 5555;
    uint32_t simSeed = 0;
    double statsIntervalVal = 0.3; //seconds !IMPORTANT this should be consistent with num_steps in ppo_cleanrl.py as it determines the step time of the ns3gym env and hence the total number of steps per episode (END_TIME/step_time). Also in generate_ppo_traces.py need to update num_steps and ns3env.Ns3Env(stepTime=X) accordingly.

    std::string flowFile = "traces/4x4/trace_4x4_load0.5_eval.txt"; // trace replayed with enableFlowFile, relative to the working directory

    CommandLine cmd;
    cmd.AddValue ("ID", "Running ID", id);
    cmd.AddValue ("StartTime", "Start time of the simulation", START_TIME);
    cmd.AddValue ("EndTime", "End time of the simulation", END_TIME);
    cmd.AddValue ("FlowLaunchEndTime", "End time of the flow launch period", FLOW_LAUNCH_END_TIME);
    cmd.AddValue ("runMode", "Running mode of this simulation: Conga, Conga-flow, Conga-ECMP, ECMP, DRL", runModeStr);
    cmd.AddValue ("randomSeed", "Random seed, 0 for random generated", randomSeed);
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

    cmd.AddValue ("congaAwareAsym", "Whether Conga is aware of the capacity of asymmetric path capacity", congaAwareAsym);


    cmd.AddValue ("enableLargeSynRetries", "Whether the SYN packet would retry thousands of times", enableLargeSynRetries);
    cmd.AddValue ("enableFastReConnection", "Whether the SYN gap will be very small when reconnecting", enableFastReConnection);
    cmd.AddValue ("enableLargeDataRetries", "Whether the data retransmission will be more than 6 times", enableLargeDataRetries);

    cmd.AddValue ("enableFlowFile", "Use predefined flows", enableFlowFile);
    cmd.AddValue ("flowFile", "Flow file to use", flowFile);
    cmd.AddValue ("writeFlowXml", "Write FlowMonitor XML and link-monitor output", writeFlowXml);
    cmd.AddValue ("queueObsAvg", "DRL: average queue depths over each step instead of a snapshot", queueObsAvg);
    cmd.AddValue ("criticExtras", "DRL: append load and unfinished-flow count to the observation", criticExtras);
    cmd.AddValue ("perDestAction", "DRL: one split per (source, destination) leaf pair instead of per source leaf", perDestAction);
    cmd.AddValue ("minLoad", "Training traffic: lowest load drawn per episode (ignored with a flow file)", minLoad);
    cmd.AddValue ("maxLoad", "Training traffic: highest load drawn per episode (ignored with a flow file)", maxLoad);

    cmd.AddValue ("writePcap", "Write pcap files", writePcap);

    cmd.AddValue ("openGymPort", "Port number for OpenGym env. Default: 5555", openGymPort);
    cmd.AddValue ("simSeed", "Seed for random generator. Default: 1", simSeed);
    cmd.Parse(argc, argv);

    NS_LOG_INFO ("Spine leaf capacity" << spineLeafCapacity);
    if (enableFlowFile) // with a trace, --load does not shape the traffic (it only stays as the critic's load input)
        NS_LOG_INFO ("load: set by the flow file (--load ignored)");
    else
        NS_LOG_INFO ("load: drawn per episode in [" << minLoad << ", " << maxLoad << "]");
    NS_LOG_INFO ("Asym reduction factor: " << asymReduction);
    NS_LOG_INFO ("runMode is " << runModeStr);
	NS_LOG_INFO ("Using flow file ? " << enableFlowFile);
    
    // ns3-gym env variables
    Time envStepTime = Seconds(statsIntervalVal); //seconds, ns3gym env step time interval

    NS_LOG_INFO ("Initialize random seed: " << randomSeed);
    if (randomSeed == 0)
    {
        srand ((unsigned)time (NULL));
    }
    else
    {
        srand (randomSeed);
    }

    if (simSeed == 0)
    {
        simSeed = (unsigned)time (NULL);
    }
    RngSeedManager::SetSeed (simSeed);
    // RngSeedManager::SetRun (randomSeed + 1);   // Set run number to 1
    // If randomSeed is 0 (default), use a time-based value for variety across resets
    if (randomSeed == 0) {
        RngSeedManager::SetRun (time(NULL) % 1000000 + 1);                           
    } else {                                                                         
        RngSeedManager::SetRun (randomSeed + 1);                                     
    }  
    
    if (!enableFlowFile) // with a trace, the traffic is fixed by the file
    {
    double min_load = minLoad;
    double max_load = maxLoad;
    load = min_load;
    if (min_load != max_load) {
      if (min_load > max_load) {
        double temp = max_load;
        max_load = min_load;
        min_load = temp;
      }
      Ptr<UniformRandomVariable> loadGen = CreateObject<UniformRandomVariable> ();
      loadGen->SetAttribute("Min", DoubleValue(min_load));
      loadGen->SetAttribute("Max", DoubleValue(max_load));
      load = loadGen->GetValue(); 
    }
    }
    if (enableFlowFile)
        NS_LOG_INFO ("# Main traffic load = set by the flow file");
    else
        NS_LOG_INFO ("# Main traffic load = " << load);

    //***** NS3-GYM interface environment ******
    Ptr<OpenGymInterface> openGymInterface = 0;
    Ptr<MyGymEnv> myGymEnv = 0;
    if (runModeStr.compare ("DRL") == 0)
    {
        openGymInterface = CreateObject<OpenGymInterface> (openGymPort);
        myGymEnv = CreateObject<MyGymEnv> (envStepTime);
        myGymEnv->SetOpenGymInterface(openGymInterface);
    }

    uint64_t SPINE_LEAF_CAPACITY = spineLeafCapacity * LINK_CAPACITY_BASE;
    uint64_t LEAF_SERVER_CAPACITY = leafServerCapacity * LINK_CAPACITY_BASE;
    Time LINK_LATENCY = MicroSeconds (linkLatency);

    double oversubRatio = static_cast<double>(SERVER_COUNT * LEAF_SERVER_CAPACITY) / (SPINE_LEAF_CAPACITY * SPINE_COUNT * LINK_COUNT);
    NS_LOG_INFO ("Over-subscription ratio: " << oversubRatio);

    NS_LOG_INFO ("Calculating request rate");
    double requestRate = load * LEAF_SERVER_CAPACITY * SERVER_COUNT / oversubRatio / (8 * AVG_FILE_SIZE) / SERVER_COUNT;
    NS_LOG_INFO ("Average request rate: " << requestRate << " per second");

    Ptr<ExponentialRandomVariable> interarrivalVariable = CreateObject<ExponentialRandomVariable> ();
    interarrivalVariable->SetAttribute ("Mean", DoubleValue (1.0/requestRate));

    RunMode runMode;
    std::vector<Flow> flows[255]; //max 256 leafs
 	
    if (enableFlowFile) {
        // The port column in trace files is unreliable (values can exceed PORT_END), so assign sequential ports.
        int sPort = PORT_START;
        ifstream flow_stream(flowFile);
		std::string line;
        if (flow_stream.is_open()) {
        	unsigned int leaf_index = 0;
            while (std::getline (flow_stream, line)) {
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
					sPort++;
					port = sPort;
				}
            	// NS_LOG_INFO("adding flow "<<start_time);
            	flows[leaf_index].push_back({src, dest, start_time, port, flowsize});	
                
            }
            flow_stream.close();
                NS_LOG_INFO("finsihed adding flows");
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
    else if (runModeStr.compare ("DRL") == 0)
    {
        runMode = DRL;
    }
    else
    {
        NS_LOG_ERROR ("The running mode should be Conga, Conga-flow, Conga-ECMP, ECMP and DRL");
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

    std::string tcpTypeId = "TcpNewReno";
    Config::SetDefault("ns3::TcpL4Protocol::SocketType", StringValue("ns3::" + tcpTypeId));

    Config::SetDefault ("ns3::TcpSocket::InitialCwnd", UintegerValue (10));
    //Config::SetDefault ("ns3::TcpSocketBase::MinRto", TimeValue (MilliSeconds (5)));
    Config::SetDefault ("ns3::TcpSocketBase::MinRto", TimeValue (Seconds (0.5)));
    //Config::SetDefault ("ns3::TcpSocketBase::ClockGranularity", TimeValue (MicroSeconds (100)));

    //** TODO verify
    // Config::SetDefault ("ns3::RttEstimator::InitialEstimation", TimeValue (MicroSeconds (80))); //test 3

    Config::SetDefault ("ns3::TcpSocket::SndBufSize", UintegerValue (4194304));

    Config::SetDefault ("ns3::TcpSocket::RcvBufSize", UintegerValue (6291456));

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
    //Ipv4CongaRoutingHelper congaRoutingHelper;
    Ipv4GlobalRoutingHelper globalRoutingHelper;

    if (runMode == CONGA || runMode == CONGA_FLOW || runMode == CONGA_ECMP || runMode == DRL)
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
        p2p.SetQueue("ns3::DropTailQueue", "MaxSize", QueueSizeValue(QueueSize("250p")));
    }
    else
    {
        p2p.SetQueue("ns3::DropTailQueue", "MaxSize", QueueSizeValue(QueueSize("10p")));
    }
    
    ipv4.SetBase ("10.1.0.0", "255.255.255.0");
    
    std::vector<Ipv4Address> leafNetworks (LEAF_COUNT);

    std::vector<Ipv4Address> serverAddresses (SERVER_COUNT * LEAF_COUNT);

    std::map<std::pair<int, int>, uint32_t> leafToSpinePath;
    std::map<std::pair<int, int>, uint32_t> spineToLeafPath;

    std::map<Ptr<Node>, std::map<uint32_t, uint64_t>> nodeIfDataRate;

    for (int i = 0; i < LEAF_COUNT; i++)
    {
        Ipv4Address network = ipv4.NewNetwork ();

        leafNetworks[i] = network;
        if (runMode == CONGA || runMode == DRL) {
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

            nodeIfDataRate[leaves.Get(i)][netDeviceContainer.Get(0)->GetIfIndex()] = LEAF_SERVER_CAPACITY; // Important for link monitor

            NS_LOG_INFO ("Leaf - " << i << " is connected to Server - " << j << " with address "
                         << interfaceContainer.GetAddress(0) << " <-> " << interfaceContainer.GetAddress (1)
                         << " with port " << netDeviceContainer.Get (0)->GetIfIndex () << " <-> " << netDeviceContainer.Get (1)->GetIfIndex ());

            serverAddresses [serverIndex] = interfaceContainer.GetAddress (1);
            // ### The following will lead to incoherent results in older version of ns3
            // if (transportProt.compare ("Tcp") == 0)
            // {
            //     tc.Uninstall (netDeviceContainer);
            // }

            if (runMode == CONGA || runMode == CONGA_FLOW || runMode == CONGA_ECMP || runMode == DRL)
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
        if (runMode == CONGA || runMode == CONGA_FLOW || runMode == CONGA_ECMP || runMode == DRL)
        {
            Ptr<Ipv4CongaRouting> congaLeaf = congaRoutingHelper.GetCongaRouting (leaves.Get (i)->GetObject<Ipv4> ());
            congaLeaf->SetLeafId (i);
            congaLeaf->SetTDre (MilliSeconds (30));
            congaLeaf->SetAlpha (0.2);
            congaLeaf->SetLinkCapacity(DataRate(SPINE_LEAF_CAPACITY));
            if (runMode == CONGA || runMode == DRL)
            {
                congaLeaf->SetFlowletTimeout (MicroSeconds (congaFlowletTimeout));
            }
            else if (runMode == CONGA_FLOW)
            {
                congaLeaf->SetFlowletTimeout (MilliSeconds (13));
            }
            else if (runMode == CONGA_ECMP)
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

                if (runMode == DRL) { // add queue devices for observations in DRL
                    myGymEnv->AddQueueDevice(netDeviceContainer.Get(0)); // leaf uplink
                    myGymEnv->AddQueueDevice(netDeviceContainer.Get(1)); // Spine downlink
                }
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
                    else
                    {
                        tc.Install (netDeviceContainer);
                    }
                }
                Ipv4InterfaceContainer ipv4InterfaceContainer = ipv4.Assign (netDeviceContainer);

                nodeIfDataRate[leaves.Get(i)][netDeviceContainer.Get(0)->GetIfIndex()] = spineLeafCapacity; // Important for link monitor
                nodeIfDataRate[spines.Get(j)][netDeviceContainer.Get(1)->GetIfIndex()] = spineLeafCapacity; // Important for link monitor

                NS_LOG_INFO ("Leaf - " << i << " is connected to Spine - " << j << " with address "
                             << ipv4InterfaceContainer.GetAddress(0) << " <-> " << ipv4InterfaceContainer.GetAddress (1)
                             << " with port " << netDeviceContainer.Get (0)->GetIfIndex () << " <-> " << netDeviceContainer.Get (1)->GetIfIndex ()
                             << " with data rate " << spineLeafCapacity);


                // ### The following will lead to incoherent results in older version of ns3
                // if (transportProt.compare ("Tcp") == 0)
                // {
                //     tc.Uninstall (netDeviceContainer);
                // }

                if (runMode == CONGA || runMode == CONGA_FLOW || runMode == CONGA_ECMP || runMode == DRL)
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
                    congaSpine->SetTDre (MilliSeconds (30));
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
    else if (runMode == DRL) {
        congaRoutingHelper.setOverrideMode(true); // necessary

        if (firstLinkAsymetric && LINK_COUNT == 2)
        {
            // the second leaf0-spine0 link is removed above, which shifts leaf 0's uplink ports and the queue observation
            NS_FATAL_ERROR ("DRL mode does not support firstLinkAsymetric with linkCount=2");
        }

        // initial load distribution: uniform over the uplinks, which follow the SERVER_COUNT server ports
        // (interface 0 is the loopback): port SERVER_COUNT + 1 + spine * LINK_COUNT + link
        for (int i = 0; i < LEAF_COUNT; i++)
        {
            for (int j = 0; j < LEAF_COUNT; j++)
            {
                if (i == j) continue;
                std::vector<PortChance> init;
                for (int k = 0; k < SPINE_COUNT * LINK_COUNT; k++)
                {
                    init.push_back({SERVER_COUNT + 1 + k, 1.0 / (SPINE_COUNT * LINK_COUNT)});
                }
                congaRoutingHelper.setPortProbability(i, j, init);
            }
        }
    }

    //double oversubRatio = static_cast<double>(SERVER_COUNT * LEAF_SERVER_CAPACITY) / (SPINE_LEAF_CAPACITY * SPINE_COUNT * LINK_COUNT);
    //NS_LOG_INFO ("Over-subscription ratio: " << oversubRatio);

    //NS_LOG_INFO ("Calculating request rate");
    //double requestRate = load * LEAF_SERVER_CAPACITY * SERVER_COUNT / oversubRatio / (8 * AVG_FILE_SIZE) / SERVER_COUNT;
    //NS_LOG_INFO ("Average request rate: " << requestRate << " per second");

    // NS_LOG_INFO ("Initialize random seed: " << randomSeed);
    // if (randomSeed == 0)
    // {
    //     srand ((unsigned)time (NULL));
    // }
    // else
    // {
    //     srand (randomSeed);
    // }

    NS_LOG_INFO ("Create applications");

    long flowCount = 0;
    long totalFlowSize = 0;
	int port_s = PORT_START;
	NS_LOG_INFO("port start : " << port_s);
    // std::ofstream outFlowFile("generated_flows_4S4L_scen1.txt");
    for (int fromLeafId = 0; fromLeafId < LEAF_COUNT; fromLeafId ++)
    {
    	if (enableFlowFile) {
    		port_s = install_applications_from_traffic(fromLeafId, servers, flowCount, totalFlowSize, SERVER_COUNT, START_TIME, END_TIME, applicationPauseThresh, applicationPauseTime, portSinkMap, port_s, flows[fromLeafId], portFlowSizeMap, lastScheduledFlowStartTime);
    		
    	} else {
            // if (fromLeafId > 0) {
            //     outFlowFile << "-" << std::endl;
            // }
    		port_s = install_applications(fromLeafId, servers, /*requestRate,*/ flowCount, totalFlowSize, SERVER_COUNT, LEAF_COUNT, START_TIME, END_TIME, FLOW_LAUNCH_END_TIME, applicationPauseThresh, applicationPauseTime, filesizeVariable /*expoGen*/,  interarrivalVariable, portSinkMap, port_s, portFlowSizeMap, lastScheduledFlowStartTime/*, outFlowFile*/);	
    	}
    	NS_LOG_INFO("port after call leaf " << fromLeafId << " : " << port_s);
        
    }
    // outFlowFile.close();

    NS_LOG_INFO ("Total flow: " << flowCount);

    NS_LOG_INFO ("Actual average flow size: " << static_cast<double> (totalFlowSize) / flowCount);

    NS_LOG_INFO ("Enabling flow monitor");
    
    Ptr<FlowMonitor> flowMonitor;
    FlowMonitorHelper flowHelper;
    flowMonitor = flowHelper.InstallAll();
    Ptr<FlowClassifier> flowClassifier = flowHelper.GetClassifier();
    //store flowMonitor, probes, classifier pointers in MyGymEnv
    if (runModeStr.compare ("DRL") == 0)
    {
        myGymEnv->SetFlowMonitor(flowMonitor);
        //myGymEnv->SetFlowProbes(allFlowProbes);
        myGymEnv->SetFlowClassifier(flowClassifier);
        myGymEnv->SetLeafCount(LEAF_COUNT);
        myGymEnv->SetSpineCount(SPINE_COUNT);
        myGymEnv->SetLinkCount(LINK_COUNT);
        myGymEnv->SetServerCount(SERVER_COUNT);

        myGymEnv->SetExpectedFlowSizes(portFlowSizeMap);
        myGymEnv->SetPortSinkMap(portSinkMap);
        myGymEnv->SetPortLeafPairs(portLeafPairMap);
        myGymEnv->SetFlowLaunchEndTime(lastScheduledFlowStartTime);
        myGymEnv->SetSimulationTimes(START_TIME, END_TIME);

        myGymEnv->saveGenLoad(load);

        // SetStopWhenNoTraffic=true tells the DRL to not train at end of simulation when no traffic is present 
        // Training (random traffic) ends the episode once every flow is served; trace replay runs to END_TIME
        // so that the results are written before ns3gym closes the simulator.
        myGymEnv->SetStopWhenNoTraffic(!enableFlowFile);

        myGymEnv->SetQueueObsAveraging(queueObsAvg, MilliSeconds(10));
        myGymEnv->SetCriticExtras(criticExtras);
        myGymEnv->SetPerDestAction(perDestAction);
    }
    
    NS_LOG_INFO ("Enabling link monitor");
    if (writePcap) {
        p2p.EnablePcap(runModeStr + "_servers", servers, true);
        p2p.EnablePcap(runModeStr + "_leafs", leaves, true);
        p2p.EnablePcap(runModeStr + "_spines", spines, true);
    }
    
    Ptr<LinkMonitor> linkMonitor = Create<LinkMonitor> ();
    for (int i = 0; i < SPINE_COUNT; i++)
    {
        std::stringstream name;
        name << "Spine " << i;
        Ptr<Ipv4LinkProbe> spineLinkProbe = Create<Ipv4LinkProbe> (spines.Get (i), linkMonitor);
        spineLinkProbe->SetProbeName (name.str ());
        spineLinkProbe->SetCheckTime (Seconds (0.01));
        // spineLinkProbe->SetDataRateAll (DataRate (SPINE_LEAF_CAPACITY));
        for (auto const& [ifIndex, rate] : nodeIfDataRate[spines.Get(i)]) {
            spineLinkProbe->SetDataRate(ifIndex, DataRate(rate));   
        } 
    }
    for (int i = 0; i < LEAF_COUNT; i++)
    {
        std::stringstream name;
        name << "Leaf " << i;
        Ptr<Ipv4LinkProbe> leafLinkProbe = Create<Ipv4LinkProbe> (leaves.Get (i), linkMonitor);
        leafLinkProbe->SetProbeName (name.str ());
        leafLinkProbe->SetCheckTime (Seconds (0.01));
        // leafLinkProbe->SetDataRateAll (DataRate (SPINE_LEAF_CAPACITY)); // careful need to take into consideration asymmetric case
        for (auto const& [ifIndex, rate] : nodeIfDataRate[leaves.Get(i)]) {
            leafLinkProbe->SetDataRate(ifIndex, DataRate(rate));
        }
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
    else if (runMode == DRL)
    {
        flowMonitorFilename << "drl-simulation-";
        linkMonitorFilename << "drl-simulation-";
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


    flowMonitorFilename << "b" << BUFFER_SIZE << ".xml";
    linkMonitorFilename << "b" << BUFFER_SIZE << "-link-utility.out";

    NS_LOG_INFO ("Start simulation");
    Simulator::Stop (Seconds (END_TIME));
    Simulator::Run ();

    // Ending simulation
    if (runModeStr.compare ("DRL") == 0)
    {
        openGymInterface->NotifySimulationEnd();
    }


    std::map<FlowId, FlowMonitor::FlowStats> stats = flowMonitor->GetFlowStats ();

    /* Do not change the output because the content is parsed by script */ 
    //TODO Compute directly the result here instead of using scripts
    NS_LOG_UNCOND("------ FLOW RESULTS ------");
    int num_flow = stats.size()/2;
    NS_LOG_UNCOND("Flow number: " << num_flow);
    double sum_throughput = 0;
    double sum_duration = 0;
    double sum_pondered_throughput = 0;
    double sum_size = 0;
    double sum_lost_packets_rate = 0;
    double sum_diff_packets_rate = 0;
    int nbFlowsInStats = 0;

    std::string modeFilename = runModeStr;
    std::transform(modeFilename.begin(), modeFilename.end(), modeFilename.begin(), ::tolower);
    // Replace '-' with '_' if any
    std::replace(modeFilename.begin(), modeFilename.end(), '-', '_');

    std::ofstream resFile("results_" + modeFilename + ".log");
    std::ofstream evoFile("flow_evolution_" + modeFilename + ".log");

    resFile << "# src dst rx tx b t fs b.fs lr dpr" << std::endl;

    std::vector<std::pair<int64_t, int64_t>> flowTimesNs;
    std::set<int64_t> datesNs;
    // std::vector<std::pair<double, double>> flowTimes;
    // std::set<double> dates;

    for (std::map<FlowId, FlowMonitor::FlowStats>::const_iterator iter = stats.begin (); iter != stats.end (); ++iter) {
        Ipv4FlowClassifier::FiveTuple t = classifier->FindFlow (iter->first);
        if (t.destinationPort <= 39000) { //only what is sent , not sent back
          nbFlowsInStats++;
        //   NS_LOG_UNCOND("Flow ID: " << iter->first << " Src Addr " << t.sourceAddress << " Dst Addr " << t.destinationAddress);
        //   NS_LOG_UNCOND("Tx Packets = " << iter->second.txPackets);
        //   NS_LOG_UNCOND("Rx Packets = " << iter->second.rxPackets);
        //   NS_LOG_UNCOND("Lost Packets = " << iter->second.lostPackets);
        //   NS_LOG_UNCOND("Dropped Packets = " << std::accumulate(iter->second.packetsDropped.begin(), iter->second.packetsDropped.end(),0));
        //   NS_LOG_UNCOND("Dropped Bytes = " << std::accumulate(iter->second.bytesDropped.begin(), iter->second.bytesDropped.end(),0));
        //   NS_LOG_UNCOND("Start Tx: " << iter->second.timeFirstTxPacket.GetSeconds() << " Last Tx: " << iter->second.timeLastTxPacket.GetSeconds());
        //   NS_LOG_UNCOND("Start Rx: " << iter->second.timeFirstRxPacket.GetSeconds() << " Last Rx: " << iter->second.timeLastRxPacket.GetSeconds());
        //   NS_LOG_UNCOND("Start Time: " << iter->second.timeFirstTxPacket.GetSeconds() << " Time: " << iter->second.timeLastRxPacket.GetSeconds()-iter->second.timeFirstTxPacket.GetSeconds());
        //   NS_LOG_UNCOND("Total Size rx=" << iter->second.rxBytes << ", tx=" << iter->second.txBytes);
          
          double duration = iter->second.timeLastRxPacket.GetSeconds()-iter->second.timeFirstTxPacket.GetSeconds();
          // in bits
          double throughput = duration > 0 ? iter->second.rxBytes * 8.0 / duration : 0;
          double throughputKbps = throughput / 1024.0;

          double lostPacketsRate = iter->second.txPackets > 0 ? (double) iter->second.lostPackets / iter->second.txPackets : 0;
          double diffPacketsRate = iter->second.txPackets > 0 ? ((double) iter->second.txPackets - iter->second.rxPackets) / iter->second.txPackets : 0;
          sum_lost_packets_rate += lostPacketsRate;
          sum_diff_packets_rate += diffPacketsRate;

        //   NS_LOG_UNCOND("Throughput: " << throughputKbps  << " Kbps");
          sum_duration += duration;
          sum_throughput += throughput;
          sum_pondered_throughput += throughput * iter->second.rxBytes;
          sum_size += iter->second.rxBytes;

          Ptr<PacketSink> sink = DynamicCast<PacketSink> (portSinkMap[t.destinationPort].Get (0));
          uint64_t sinkRx = sink->GetTotalRx();
        //   NS_LOG_UNCOND("Total Bytes Received from sink: " << sinkRx);

          // results.log format: src dst rx tx b t fs b.fs
          resFile << t.sourceAddress << " " 
                  << t.destinationAddress << " "
                  << iter->second.rxBytes << " "
                  << iter->second.txBytes << " "
                  << throughputKbps << " "
                  << duration << " "
                  << sinkRx << " "
                  << (throughputKbps * sinkRx) << " "
                  << lostPacketsRate << " "
                  << diffPacketsRate << std::endl;

          int64_t startTxNs = iter->second.timeFirstTxPacket.GetNanoSeconds();
          int64_t lastTxNs = iter->second.timeLastTxPacket.GetNanoSeconds();
          flowTimesNs.push_back({startTxNs, lastTxNs});
          datesNs.insert(startTxNs);
          datesNs.insert(lastTxNs);            
        //   double startTx = iter->second.timeFirstTxPacket.GetSeconds();
        //   double lastTx = iter->second.timeLastTxPacket.GetSeconds();
        //   flowTimes.push_back({startTx, lastTx});
        //   dates.insert(startTx);
        //   dates.insert(lastTx);
        }
    }

    // // Sort flowGen by start time and write to gen file
    // std::sort(flowGen.begin(), flowGen.end(), [](const std::pair<uint64_t, double>& a, const std::pair<uint64_t, double>& b) {
    //     return a.second < b.second;
    // });
    // for (auto const& g : flowGen) {
    //     genFile << g.first << " " << g.second << std::endl;
    // }
    // genFile.close();

    if (num_flow > 0) {
        NS_LOG_UNCOND("nbFlow in stats = " << nbFlowsInStats);
        NS_LOG_UNCOND("mean throughput = " << sum_throughput / num_flow);
        NS_LOG_UNCOND("pondered mean throughput = " << sum_pondered_throughput / sum_size);
        NS_LOG_UNCOND("mean duration = " << sum_duration / num_flow);
        NS_LOG_UNCOND("mean lost packets rate = " << sum_lost_packets_rate / num_flow);
        NS_LOG_UNCOND("mean diff packets rate = " << sum_diff_packets_rate / num_flow);

        // Footer for results.log: #wb=sum1/sum2, wt=sum3/sum4 , fs=sum5/sum4
        // sum1 = sum(b.fs), sum2 = sum(fs), sum3 = sum(t), sum4 = num_flow, sum5 = sum(fs)
        double wb = sum_size > 0 ? (sum_pondered_throughput / 1024.0) / sum_size : 0;
        double wt = sum_duration / num_flow;
        double fs = sum_size / num_flow;
        resFile << "#wb=" << wb << ", wt=" << wt << " , fs=" << fs << ", lr=" << sum_lost_packets_rate / num_flow << ", dpr=" << sum_diff_packets_rate / num_flow << std::endl;
    }
    resFile.close();

    // Flow evolution
    if (!datesNs.empty()) {
        std::vector<int64_t> sortedDatesNs(datesNs.begin(), datesNs.end());
        std::map<int64_t, int> countMap;
        for (auto const& dNs : sortedDatesNs) {
            countMap[dNs] = 0;
        }

        for (auto const& flow : flowTimesNs) {
            int64_t start = flow.first;
            int64_t end = flow.second;
            auto itStart = std::lower_bound(sortedDatesNs.begin(), sortedDatesNs.end(), start);
            auto itEnd = std::lower_bound(sortedDatesNs.begin(), sortedDatesNs.end(), end);

            for (auto it = itStart; it != itEnd; ++it) {
                countMap[*it]++;
            }
        }

        evoFile << std::fixed << std::setprecision(6);
        for (auto const& dNs : sortedDatesNs) {
            evoFile << (dNs/1000000000.0) << " " << countMap[dNs] << std::endl;
        }
    }

    evoFile.close();

    if (writeFlowXml)
    {
        flowMonitor->SerializeToXmlFile(flowMonitorFilename.str (), true, true);
        linkMonitor->OutputToFile (linkMonitorFilename.str (), &LinkMonitor::DefaultFormat);
    }
    
    
    Simulator::Destroy ();
    NS_LOG_INFO ("Stop simulation");
}
