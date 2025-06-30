

#include "ns3/object.h"
#include "ns3/core-module.h"
#include "ns3/wifi-module.h"
#include "ns3/node-list.h"
#include "ns3/log.h"
#include <sstream>
#include <iostream>
#include <cmath>
#include "mygym.h"
#include "ns3/ipv4-conga-routing-helper.h"

extern ns3::Ipv4CongaRoutingHelper congaRoutingHelper;

namespace ns3 {

NS_LOG_COMPONENT_DEFINE ("MyGymEnv");

NS_OBJECT_ENSURE_REGISTERED (MyGymEnv);


MyGymEnv::MyGymEnv ()
{
  NS_LOG_FUNCTION (this);
  m_currentNode = 0;
}

MyGymEnv::MyGymEnv (Time stepTime)
{
  NS_LOG_FUNCTION (this);
  m_currentNode = 0;
  m_interval = stepTime;
  Simulator::Schedule (Seconds(0.0), &MyGymEnv::ScheduleNextStateRead, this);
}

void
MyGymEnv::ScheduleNextStateRead ()
{
  NS_LOG_FUNCTION (this);
  Simulator::Schedule (m_interval, &MyGymEnv::ScheduleNextStateRead, this);
  Notify();
}

MyGymEnv::~MyGymEnv ()
{
  NS_LOG_FUNCTION (this);
}

TypeId
MyGymEnv::GetTypeId (void)
{
  static TypeId tid = TypeId ("MyGymEnv")
    .SetParent<OpenGymEnv> ()
    .SetGroupName ("OpenGym")
    .AddConstructor<MyGymEnv> ()
  ;
  return tid;
}

void
MyGymEnv::DoDispose ()
{
  NS_LOG_FUNCTION (this);
}

Ptr<OpenGymSpace>
MyGymEnv::GetActionSpace()
{
  NS_LOG_FUNCTION (this);
  if (m_isDQN == 0) {
    uint32_t n_actions = 16;
       // NS_LOG_UNCOND ("GetActionSpace: " << space);
    float low = -1.0;
    float high = 1.0;
    std::vector<uint32_t> shape = {n_actions,};
    std::string dtype = TypeNameGet<float> ();
    Ptr<OpenGymBoxSpace> space = CreateObject<OpenGymBoxSpace> (low, high, shape, dtype);
    return space;
  } else {
    std::cout << "***DQN*** " << m_isDQN << " " << m_DQN_actions.size() << std::endl;
    Ptr<OpenGymDiscreteSpace> space = CreateObject<OpenGymDiscreteSpace> (m_DQN_actions.size());
    return space;
  }
}

Ptr<OpenGymSpace>
MyGymEnv::GetObservationSpace()
{
  NS_LOG_FUNCTION (this);
  uint32_t parameterNum = 32;//8;//5;//10;
  float low = 0.0;
  float high = 100.0;
  std::vector<uint32_t> shape = {parameterNum,};
  std::string dtype = TypeNameGet<double> ();
  Ptr<OpenGymBoxSpace> space = CreateObject<OpenGymBoxSpace> (low, high, shape, dtype);
  NS_LOG_UNCOND ("GetObservationSpace: " << space);
  return space;
}

bool
MyGymEnv::GetGameOver()
{
  NS_LOG_FUNCTION (this);
  bool isGameOver = false;

  NS_LOG_UNCOND ("MyGetGameOver: " << isGameOver);
  return isGameOver;
}


Ptr<OpenGymDataContainer>
MyGymEnv::GetObservation()
{
  NS_LOG_FUNCTION (this);
  uint32_t parameterNum = 32;//8; //5;//10;
  double arrivals = 0.0;
  double departures = 0.0;
  ns3::Time currentTime = Simulator::Now();
  double now = currentTime.GetSeconds();
   
  std::vector<uint32_t> shape = {parameterNum,};

  Ptr<OpenGymBoxContainer<double> > box = CreateObject<OpenGymBoxContainer<double> >(shape);
  
  GetFlowStatistics(this);
  auto table = congaRoutingHelper.getAllCongestionTables();
   NS_LOG_UNCOND("Conga CE Table size " << table.size());
  // print the congestion table for all leaf switches 
  for (auto srcLeaf : table) {
    NS_LOG_INFO("###### Leaf src : " << srcLeaf.first);
    for (auto dstLeaf : srcLeaf.second) {
      NS_LOG_INFO("	-- dst : " << dstLeaf.first); 
      for (auto port : dstLeaf.second) {
        CongestionInfo congestion = port.second;
        NS_LOG_UNCOND("		port " << port.first << ", ce:" << congestion.CE);
        //box->AddValue(congestion.CE);
      }
    }
  }
  for (int i = 0; i < 4; i++) {
       for (int j = 0; j < 4; j++) {
          for (int k = 9; k <= 10; k++) {
            box->AddValue((double)table[i][j][k].CE);
          }
       }
  }
         

  // what is the worst congestion from leaf 0 to leaf 1 on port 9 ?
  //NS_LOG_INFO("Congestion leaf 1 -> 0 for port 9 : " << table[0][1][9].CE);


  //box->AddValue(m_load);

//  box->AddValue(arrivals-departures);

  //box->AddValue(m_mpls_load);
  //box->AddValue(10.0*m_mpls_latency);
  //box->AddValue(10.0*m_mpls_loss);
  //box->AddValue(10.0*m_mpls_latency*sqrt(m_mpls_loss));
  
  //box->AddValue(m_mpls_link_util);

  //box->AddValue(m_internet_load);
  //box->AddValue(10.0*m_internet_latency);
  //box->AddValue(10.0*m_internet_latency*sqrt(m_internet_loss));
  //box->AddValue(10.0*m_internet_loss);
  //box->AddValue(m_internet_link_util);
    
  NS_LOG_UNCOND ("MyGetObservation at "<<now<<" :"  << box);
  return box;
}

float
MyGymEnv::GetReward()
{
  NS_LOG_FUNCTION (this);
  ns3::Time currentTime = Simulator::Now();
  double now = currentTime.GetSeconds();
  float reward = 1.0;
  int reward_type = 2;
  double alpha = 1.0;
  double coeff = 1.0;
  double beta = 1.0;
  std::string reward_name = "None";
  /*int reward_type = config.parameters["simulation.reward"];
  double alpha = config.parameters["simulation.alpha"];
  double beta = config.parameters["simulation.beta"];
  double coeff = (pow(m_gen_load, alpha))/beta;
  std::string reward_name = "None";
  */
  switch (reward_type) 
  {
    case MyRewardType::loss:
      reward =  -10.0*m_lostPackets/coeff;
      reward_name = "loss";
      break;
    case MyRewardType::delay:
       reward = -10.0*m_latency/coeff;
       reward_name = "delay";
       break;
    case MyRewardType::throughput:
       //if (m_load == 0) reward = 0.0;
       //else if (m_load > 1.0) reward  = -(1.0 - m_throughput_norm);
       //else reward = -(1.0 - m_throughput_norm/m_load);
       //if (reward > 0) reward = 0.0; //sometimes load was miscalculated
       //if (m_lostPackets == 0.0) reward=0.0;
       //else reward =  -(1.0 - m_throughput_norm);
       //reward = -(1.0 - m_throughput);
       reward = m_throughput/100.0;
       reward = reward/coeff;
       reward_name = "throughput";
       break;
     case MyRewardType::satisfaction:
       reward = -(1.0 - m_sum_demand_satisfaction)/coeff;
       reward_name = "satisfaction";
       break;
    case MyRewardType::delayloss:
       reward = -100.0*m_latency*sqrt(0.01 + m_lostPackets);
       reward_name = "delayloss";
       break;
    case MyRewardType::delaylossload:
        reward = -100.0*m_latency*sqrt(0.01 + m_lostPackets)/coeff; //scaling
        reward_name = "delaylossload";
        break;
    default: 
    //  NS_LOG_UNCOND ("No Matching Reward Function!");
       reward_name = "NotFound";
       break;
  }
 
  if (now != 0) m_sum_reward += reward;
  NS_LOG_UNCOND ("RewardType: " << reward_name);
  NS_LOG_UNCOND ("MyGetReward: " << reward <<" MySumReward: "<<m_sum_reward);
  NS_LOG_UNCOND ("m_latency: " << m_latency);
  NS_LOG_UNCOND ("m_sum_demand_satisfaction: " << m_sum_demand_satisfaction <<"inverse "<<1.0-m_sum_demand_satisfaction);
  return reward;
}

std::string
MyGymEnv::GetExtraInfo()
{
  NS_LOG_FUNCTION (this);
  std::string myInfo = "info";
  NS_LOG_UNCOND("MyGetExtraInfo: " << myInfo);
  return myInfo;
}

bool
MyGymEnv::ExecuteActions(Ptr<OpenGymDataContainer> action)
{
  NS_LOG_FUNCTION (this);
  //Ptr<OpenGymBoxSpace> actions = DynamicCast<OpenGymBoxSpace>(action);
  //TODO
  double split_ratio = 0.0;
  if (m_isDQN == 0) {
    Ptr<OpenGymBoxContainer<float> > box = DynamicCast<OpenGymBoxContainer<float> >(action);
    std::vector<float> actionVector = box->GetData();
    //split_ratio =  actionVector.at(0); 
    //setPortProbability allows to set the probability of a new flowlet/flow being assigned to a port, it takes a list of ports with probabilities for each.
    //it only works in override mode (setOverrideMode(true))

    congaRoutingHelper.setOverrideMode(true); // necessary
    for (int i = 0; i < 4; i++) {
       for (int j = 0; j < 4; j++) {
            double prob = (1.0 + actionVector.at(i*j))/2.0;
            if (prob < 0) prob = 0;
            if (prob > 1) prob = 1;
          //if (i != j) {
            /*PortChance p1 = {1, actionVector.at(i*j + 0)};
            PortChance p2 = {2, actionVector.at(i*j + 1)};
            PortChance p3 = {3, actionVector.at(i*j + 2)};
            PortChance p4 = {4, actionVector.at(i*j + 3)};
            PortChance p5 = {5, actionVector.at(i*j + 4)};
            PortChance p6 = {6, actionVector.at(i*j + 5)};
            PortChance p7 = {7, actionVector.at(i*j + 6)};
            PortChance p8 = {8, actionVector.at(i*j + 7)};*/
            PortChance p9 = {9, prob};
            PortChance p10 = {10, 1.0 - prob};
            std::cout << "Execute Action " << i << "->" << j << ": ";
            for (int k = 0; k < 1; k++) {
                std::cout <<" "<< prob;
            }
            std::cout <<std::endl;
            //std::cout << "Execute Action " << i << "->" << j << std::vector({p1, p2, p3, p4, p5, p6, p7, p8, p9, p10})<< std::endl;
 
            congaRoutingHelper.setPortProbability(i, j, std::vector({ p9, p10}));
          //}
        }
     }
  } 
  else {
    Ptr<OpenGymDiscreteContainer> discrete = DynamicCast<OpenGymDiscreteContainer>(action);
    double delta_ratio = m_DQN_actions[discrete->GetValue()];
    //split_ratio = m_controller->GetRatio();
    split_ratio = delta_ratio;//split_ratio + delta_ratio;
    //clip between -1 and 1
    if (split_ratio < -1.0) split_ratio = -1.0;
    if (split_ratio > 1.0) split_ratio = 1.0;
    std::cout << "DQN new ratio: " << delta_ratio << " ";
  }

  //m_controller->SetRatio(split_ratio);
   
  return true;
}

void 
MyGymEnv::SetFlowMonitor(Ptr<FlowMonitor> flowMonitor)
{
  m_flowMonitor = flowMonitor;
}

void 
MyGymEnv::SetFlowClassifier(Ptr<FlowClassifier> flowClassifier)
{
  m_flowClassifier = flowClassifier;
}

double 
MyGymEnv::CalculateUtility(int dst_port, double step_size, double rx_data, double demand_rate) 
{
  ns3::Time currentTime = Simulator::Now();
  double now = currentTime.GetSeconds();
  double utility = 0.0;

  double slot_start_time = now - step_size;

  double start_time = m_flows[dst_port].first;
  double end_time = m_flows[dst_port].second;
  //overhead bytes 20 IP, 20 TCP, 12 TCP options
  // As cbrBitrate is mostly Data rate and doesnt count headers.
  demand_rate = 552.0*demand_rate/500.0; 
  //XX assuming packet size 500 TODO read packet size from config.json
  if ((start_time < slot_start_time) && (end_time > now))
     utility = (rx_data/(demand_rate*step_size)) ;
  else if ((start_time < slot_start_time) && (end_time < now) && (end_time > slot_start_time))
     utility = (rx_data/(demand_rate*(end_time-slot_start_time))) ; //we ignore end_time < slot_start_time
  else if ((start_time > slot_start_time) && (end_time > now))
     utility =  (rx_data/(demand_rate*(now - start_time)));
  else if ((start_time > slot_start_time) && (end_time < now))
     utility =  (rx_data/(demand_rate*(end_time - start_time)));

  if (utility > 1.0) utility = 1.0;//
  //std::cout<<" Utility "<<dst_port<<" "<<start_time<<" "<<end_time<<" "<<rx_data<<" "<<demand_rate<<" "<<utility<<" ;";
  return utility;
}

void
MyGymEnv::GetFlowStatistics (Ptr<MyGymEnv> env)
{
  
  // get access, internet and mpls link capacities from config -- in bps
  uint64_t accessLinkCapacity = 1000000;//config.parameters["simulation.accessLink.dataRateBps"]; 
  //uint64_t internetLinkCapacity = config.parameters["simulation.internetLink.dataRateBps"]; // datarates for links along the Internet path in bps
  //uint64_t mplsLinkCapacity = config.parameters["simulation.mplsLink.dataRateBps"];  // datarates for links along the MPLS path in bps
  uint64_t cbrDataRateBps = 150000; //config.parameters["simulation.traffic.cbr.bitrateBps"];
  double step_size = 2.0;//config.parameters["simulation.statsInterval"];
  uint64_t seed = 1.0;//config.parameters["simulation.seed"];
  
  // Getting flow monitor statistics
  NS_LOG_UNCOND ("GetFlowStatistics");
  env->m_flowMonitor->CheckForLostPackets();
  Ptr<Ipv4FlowClassifier> classifier = DynamicCast<Ipv4FlowClassifier>(m_flowClassifier);
  FlowMonitor::FlowStatsContainer stats = env->m_flowMonitor->GetFlowStats();
  //TODO schedule
  //Simulator::Schedule ( currentTime , &ScheduleNextStateReadFlowStats, stats, openGymInterface);
  int64_t aggregate_latency = 0;
  int64_t aggregate_jitter = 0;
  uint32_t aggregate_lostPackets = 0;
  double aggregate_throughput = 0;
  uint32_t aggregate_rxPackets = 0;
  double aggregate_link_util = 0;
  uint32_t background_bits = 0;
  int demand_flows = 0.0;

  int number_flows = 0;
  int total_departures = 0;

  m_sum_demand_satisfaction = 0;
  // Collect specific data for each flow of the semi-simulation
  for (auto it = stats.begin(); it != stats.end(); ++it) {
    
    Ipv4FlowClassifier::FiveTuple fiveTuple = classifier->FindFlow(it->first); 
    uint32_t rxPackets = it->second.rxPackets - lastStats[it->first].rxPackets;

    //focus only on active flows by checking rxPackets delta from the last time. 
    // But sometimes they can be 0 even for active flows.
    if (1) {
     
     if (rxPackets != 0) {  
      aggregate_rxPackets += rxPackets;

      int64_t latency = it->second.delaySum.GetNanoSeconds() - lastStats[it->first].delaySum.GetNanoSeconds();
      aggregate_latency += latency;
      // Getting jitter in nanoseconds
      int64_t jitter = it->second.jitterSum.GetNanoSeconds() - lastStats[it->first].jitterSum.GetNanoSeconds();
      aggregate_jitter += jitter;
      // Getting lost packets in a flow
      uint32_t lostPackets = static_cast<uint32_t>(it->second.lostPackets - lastStats[it->first].lostPackets);
      aggregate_lostPackets += lostPackets;
      
      double throughput 
        = (it->second.rxBytes - lastStats[it->first].rxBytes) * 8.0
        /m_interval.GetSeconds();
      aggregate_throughput += throughput;
      //std::cout<< it->second.rxBytes <<" "<< lastStats[it->first].rxBytes<<" ";
      m_sum_demand_satisfaction += CalculateUtility(fiveTuple.destinationPort, step_size, (it->second.rxBytes - lastStats[it->first].rxBytes) * 8.0, cbrDataRateBps); 
      
  
     number_flows++; //Now will calculate only active flows
     }
     else {
      // rx packets delta was 0 thus calculate recent departures
      total_departures++; 

     }
    } 
  }
  //The next function also calculates m_internet_load and m_mpls_load
  //demand_flows = GetDemandFlows(step_size, cbrDataRateBps);
  //if (demand_flows == 0.0) demand_flows = 1.0;

  //m_sum_demand_satisfaction = m_sum_demand_satisfaction/demand_flows;

  //Calculate arrivals and departures
  //m_recent_departures = total_departures - m_last_total_departures;
  //m_recent_arrivals  = number_flows + m_recent_departures - m_last_number_flows;

  m_last_number_flows = number_flows;
  m_last_total_departures = total_departures;

  //To avoid dividing by 0
  if (aggregate_rxPackets == 0) aggregate_rxPackets = 1;
  aggregate_jitter = aggregate_jitter/aggregate_rxPackets;
  aggregate_latency = aggregate_latency/aggregate_rxPackets;
  aggregate_lostPackets = aggregate_lostPackets;
  aggregate_throughput = aggregate_throughput;
  
  double total_remaining_flows = ((500.0/552.0)*m_load/cbrDataRateBps);
  // Display in real time the data
  //std::cout << "Flow " << " (" << t.sourceAddress << " -> " << t.destinationAddress << ")\n";
  std::cout << "  Overall Latency: " << aggregate_latency << std::endl;
  std::cout << "  Overall Jitter: " << aggregate_jitter << std::endl;
  std::cout << "  Overall Lost Packets: " << aggregate_lostPackets << std::endl;
  std::cout << "  Overall Throughput: " << aggregate_throughput << std::endl;
  std::cout << "  Overall  Number flows (remaining): " << number_flows << "(" <<total_remaining_flows<<")"<< std::endl;
  std::cout << "  Overall  rx Packets: " << aggregate_rxPackets << std::endl;
  std::cout << "  +++Arrivals: " << m_recent_arrivals << std::endl;
  std::cout << "  ---Departures: " << m_recent_departures << std::endl;
  
  ns3::Time currentTime = Simulator::Now();
  std::cout << "Demand Flows: "<< demand_flows<< " Demand Satisfaction: "<< m_sum_demand_satisfaction <<std::endl;
  std::cout << "Getflowstats Time: " << currentTime << std::endl;

  //store last stats to get delta if needed.
  lastStats = stats;
  
  //env->m_latency = aggregate_latency;
  //env->m_jitter = aggregate_jitter;
  //env->m_lostPackets = aggregate_lostPackets;
  //m_latency =  aggregate_latency;
  
  m_latency = aggregate_latency/1000000000.0;
  m_jitter = aggregate_jitter/1000000000.0;
  if (aggregate_rxPackets == 0) m_lostPackets = 0.0;
  else m_lostPackets = (double) aggregate_lostPackets/(double)aggregate_rxPackets;
  m_throughput = aggregate_throughput/10000000.0;
  //m_throughput_norm = aggregate_throughput/((double)(internetLinkCapacity) + (double)(mplsLinkCapacity));
  std::cout << "load:"<< m_load << std::endl;
  std::cout << "actual ratio:"<< m_ratio_actual << std::endl;

  //std::cout << "NETSTATS:"<< seed <<","<<m_sum_demand_satisfaction<<","<<m_latency<<","<<m_lostPackets  <<","<< m_mpls_latency <<","<< m_mpls_loss <<","<<m_internet_latency  <<","<<m_internet_loss <<","<<background_bits  << ","<< aggregate_throughput << std::endl;
  
}

} // ns3 namespace