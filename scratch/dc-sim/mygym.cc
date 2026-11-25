

#include "ns3/object.h"
#include "ns3/core-module.h"
#include "ns3/point-to-point-module.h"
#include "ns3/wifi-module.h"
#include "ns3/node-list.h"
#include "ns3/log.h"
#include <sstream>
#include <iostream>
#include <cmath>
#include "mygym.h"
#include "ns3/ipv4-conga-routing-helper.h"

#include "ns3/applications-module.h"
#include <algorithm>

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

  UpdateEpisodeDone();
  Notify();

  if (!m_episodeDone) 
  {
    Simulator::Schedule (m_interval, &MyGymEnv::ScheduleNextStateRead, this);
  }
  else
  {
    NS_LOG_UNCOND ("RL episode done at " << Simulator::Now().GetSeconds()
                   << "s; no more OpenGym notifications will be scheduled.");
  }
  // Simulator::Schedule (m_interval, &MyGymEnv::ScheduleNextStateRead, this);
  // Notify();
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
  NS_LOG_FUNCTION(this);

  if (m_isDQN == 0)
  {
    uint32_t n_actions = ActionSize();

    float low = 0.0;
    float high = 1.0;

    std::vector<uint32_t> shape = {n_actions};
    std::string dtype = TypeNameGet<float>();

    Ptr<OpenGymBoxSpace> space =
        CreateObject<OpenGymBoxSpace>(
            low,
            high,
            shape,
            dtype);

    if (m_lastActions.empty())
    {
      m_lastActions.assign(n_actions, 0.0f);
    }

    return space;
  }
  else
  {
    Ptr<OpenGymDiscreteSpace> space =
        CreateObject<OpenGymDiscreteSpace>(
            m_DQN_actions.size());

    return space;
  }
}

// Ptr<OpenGymSpace>
// MyGymEnv::GetActionSpace()
// {
//   NS_LOG_FUNCTION (this);
//   if (m_isDQN == 0) {
//     // uint32_t n_actions = m_leafCount * (m_leafCount - 1); //16 ; // TODO FIX !!
//     uint32_t n_actions = m_leafCount * (m_spineCount); //16 ; 
//        // NS_LOG_UNCOND ("GetActionSpace: " << space);
//     float low = -1.0;
//     float high = 1.0;
//     std::vector<uint32_t> shape = {n_actions,};
//     std::string dtype = TypeNameGet<float> ();
//     Ptr<OpenGymBoxSpace> space = CreateObject<OpenGymBoxSpace> (low, high, shape, dtype);

//     // Initialize m_lastActions with zeros
//     if (m_lastActions.empty()) {
//       m_lastActions.assign(n_actions, 0.0f);
//     }

//     return space;
//   } else {
//     std::cout << "***DQN*** " << m_isDQN << " " << m_DQN_actions.size() << std::endl;
//     Ptr<OpenGymDiscreteSpace> space = CreateObject<OpenGymDiscreteSpace> (m_DQN_actions.size());
//     return space;
//   }
// }

Ptr<OpenGymSpace>
MyGymEnv::GetObservationSpace()
{
  NS_LOG_FUNCTION (this);
  // uint32_t parameterNum = m_leafCount * (m_leafCount - 1) * m_spineCount * m_linkCount; //32;//8;//5;//10;

  uint32_t congaSize = m_leafCount * (m_leafCount - 1) * m_spineCount * m_linkCount; // the CE metrics from CONGA agents
  uint32_t queueSize = m_leafCount * m_spineCount * m_linkCount * 2;
  uint32_t actionSize = ActionSize();

  uint32_t parameterNum = congaSize + queueSize + actionSize + (m_criticExtras ? 2 : 0);

  float low = 0.0;
  float high = 100.0;
  std::vector<uint32_t> shape = {parameterNum,};
  std::string dtype = TypeNameGet<double> ();
  Ptr<OpenGymBoxSpace> space = CreateObject<OpenGymBoxSpace> (low, high, shape, dtype);
  NS_LOG_UNCOND ("GetObservationSpace: " << space << " (Total size: " << parameterNum << ")");
  return space;
}

void
MyGymEnv::AddQueueDevice(Ptr<NetDevice> device) {
  m_leafQueueDevices.push_back(device);
} 

bool
MyGymEnv::GetGameOver()
{

  NS_LOG_FUNCTION (this);
  UpdateEpisodeDone();
  NS_LOG_UNCOND ("MyGetGameOver: " << m_episodeDone);
  return m_episodeDone;

  // NS_LOG_FUNCTION (this);
  // bool isGameOver = false;

  // NS_LOG_UNCOND ("MyGetGameOver: " << isGameOver);
  // return isGameOver;
}


Ptr<OpenGymDataContainer>
MyGymEnv::GetObservation()
{
  NS_LOG_FUNCTION (this);
  // uint32_t parameterNum = m_leafCount * (m_leafCount - 1) * m_spineCount * m_linkCount; //32;//8; //5;//10; // number of paths between leafs

  uint32_t congaSize = m_leafCount * (m_leafCount - 1) * m_spineCount * m_linkCount;
  uint32_t queueSize = m_leafCount * m_spineCount * m_linkCount * 2;
  uint32_t actionSize = ActionSize();

  uint32_t parameterNum = congaSize + queueSize + actionSize + (m_criticExtras ? 2 : 0);

  double arrivals = 0.0;
  double departures = 0.0;
  ns3::Time currentTime = Simulator::Now();
  double now = currentTime.GetSeconds();
  NS_LOG_INFO("* GetObservation at  : " << now);
   
  std::vector<uint32_t> shape = {parameterNum,};

  Ptr<OpenGymBoxContainer<double> > box = CreateObject<OpenGymBoxContainer<double> >(shape);
  
  GetFlowStatistics(this);
  auto table = congaRoutingHelper.getAllCongestionTables();
  //  NS_LOG_UNCOND("Conga CE Table size " << table.size());
  // print the congestion table for all leaf switches 
  // for (auto srcLeaf : table) {
  //   NS_LOG_INFO("###### Leaf src : " << srcLeaf.first);
  //   for (auto dstLeaf : srcLeaf.second) {
  //     NS_LOG_INFO("	-- dst : " << dstLeaf.first); 
  //     for (auto port : dstLeaf.second) {
  //       CongestionInfo congestion = port.second;
  //       NS_LOG_INFO("		port " << port.first << ", ce:" << congestion.CE);
  //       //box->AddValue(congestion.CE);
  //     }
  //   }
  // }

  // CONGA CE values
  for (int i = 0; i < m_leafCount; i++) {
       for (int j = 0; j < m_leafCount; j++) {
         if (i == j) continue;
          for (int k = 0; k < m_spineCount; k++) {
            for (int l = 0; l < m_linkCount; l++) {
              box->AddValue((double)table[i][j][UplinkPort(k, l)].CE);
            }
          }
       }
  }

  // Local Leaf Queue Depths
  bool useQueueAvg = m_queueAvg && m_queueSamples > 0 && m_queueSum.size() == m_leafQueueDevices.size();
  for (size_t qi = 0; qi < m_leafQueueDevices.size(); qi++) {
    auto const& dev = m_leafQueueDevices[qi];
    Ptr<PointToPointNetDevice> p2pDev = DynamicCast<PointToPointNetDevice>(dev);
    if (useQueueAvg) {
      box->AddValue(m_queueSum[qi] / m_queueSamples);
    } else if (p2pDev) {
      Ptr<Queue<Packet>> q = p2pDev->GetQueue();
      double qDepth = (double)  q->GetNPackets();
      box->AddValue(qDepth);
      // NS_LOG_INFO("Queue device " << dev << " has " << qDepth << " packets in queue.");
    } else {
      // NS_LOG_WARN("NetDevice " << dev << " does not have a Queue.");
      box->AddValue(0.0); // Add a default value if no queue is found
    }
  }

  if (useQueueAvg) {
    std::fill(m_queueSum.begin(), m_queueSum.end(), 0.0);
    m_queueSamples = 0;
  }

  // Last actions
  for (float val : m_lastActions) {
    box->AddValue((double)val);
  }

  // Critic-only extras (the actor ignores them): generated load and unfinished flows, both known to the simulator
  if (m_criticExtras) {
    box->AddValue(m_gen_load);
    box->AddValue(m_unfinishedFlows / 100.0);
  }

  // std::map<int, std::map<uint32_t, std::vector<PortChance>>> probas = congaRoutingHelper.getAllLeafPortProbabilities();
  //   NS_LOG_INFO("#### Port chances:");
  //   for (auto srcLeaf : probas) {
  //     NS_LOG_INFO(" ## Leaf src: "<<srcLeaf.first);
  //     for (auto dstChances : srcLeaf.second) {
  //         NS_LOG_INFO("  * dst: "<<dstChances.first);
  //         for (auto portChance : dstChances.second) {
  //           NS_LOG_INFO("     - port: "<<portChance.port<<" | proba = "<<portChance.proba);
  //         }
  //     }
  //   }

         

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
  double now = Simulator::Now().GetSeconds();
  // Reward: -(flows started and not yet fully delivered)/100, counted in GetFlowStatistics.
  // Summed over an episode it is proportional to the total flow completion time, so maximizing it minimizes mean FCT.
  // The same count split by (source, destination) leaf pair is sent in GetExtraInfo ("pair_unfinished") for the
  // per-pair rewards computed in Python.
  float reward = -(m_unfinishedFlows / 100.0);

  if (now != 0) m_sum_reward += reward;
  NS_LOG_UNCOND ("MyGetReward: " << reward <<" MySumReward: "<<m_sum_reward);
  return reward;
}

std::string
MyGymEnv::GetExtraInfo()
{
  NS_LOG_FUNCTION (this);
  //std::string myInfo = "info";

  // Create a JSON-like string
  std::stringstream ss;
  ss << "{"
     << "\"latency\": " << m_latency << ", "
     << "\"avg_throughput\": " << (m_total_throughput / m_stats_count) << ", "
     << "\"avg_log_throughput\": " << (m_total_log_throughput / m_stats_count) << ", "
     << "\"avg_perflow_throughput\": " << (m_total_perflow_throughput / m_stats_count) << ", "
     << "\"nb_flow\": " << m_last_number_flows << ", "
     << "\"loss\": " << m_lostPackets << ", "
     << "\"unfinished\": " << m_unfinishedFlows << ", "
     << "\"pair_unfinished\": [";
  for (size_t k = 0; k < m_pairUnfinished.size(); k++)
  {
    ss << (k ? ", " : "") << m_pairUnfinished[k];
  }
  ss << "]"
    //  << "\"satisfaction\": " << m_sum_demand_satisfaction << ", "
    //  << "\"load\": " << m_load
     << "}";
  std::string myInfo = ss.str();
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
  if (m_isDQN == 0)
  {
      Ptr<OpenGymBoxContainer<float>> box =
          DynamicCast<OpenGymBoxContainer<float>>(action);

      std::vector<float> actionVector = box->GetData();
      if (actionVector.size() != ActionSize())
      {
          NS_FATAL_ERROR("ExecuteActions: got " << actionVector.size() << " values, expected " << ActionSize()
                         << (m_perDestAction ? " (per-destination mode)" : " (per-leaf mode)"));
      }

      m_lastActions = actionVector;

      congaRoutingHelper.setOverrideMode(true);


      // Per source leaf (default): one split, applied to every destination.
      // Per destination (--perDestAction): one split per (source, destination), index (i*(L-1) + jj)*S + k,
      // jj = destination index with the source skipped (same order as the CE block of the observation).
      for (int i = 0; i < m_leafCount; i++)
      {
          int jj = 0;
          for (int j = 0; j < m_leafCount; j++)
          {
              if (i == j)
                  continue;
              int actionIndex = m_perDestAction ? (i * (m_leafCount - 1) + jj) * m_spineCount : i * m_spineCount;
              jj++;

              std::vector<PortChance> probs;
              double sum = 0;
              for (int k = 0; k < m_spineCount; k++)
              {
                  sum += std::max(0.0f, actionVector[actionIndex + k]);
              }
              for (int k = 0; k < m_spineCount; k++)
              {
                  // a spine's share is spread evenly over its parallel links (1 by default)
                  double p = (sum < 1e-12) ? 1.0 / m_spineCount : std::max(0.0f, actionVector[actionIndex + k]) / sum;
                  for (int l = 0; l < m_linkCount; l++)
                  {
                      probs.push_back({UplinkPort(k, l), p / m_linkCount});
                  }
              }
              congaRoutingHelper.setPortProbability(i, j, probs);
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

// bool
// MyGymEnv::ExecuteActions(Ptr<OpenGymDataContainer> action)
// {
//   NS_LOG_FUNCTION (this);
//   //Ptr<OpenGymBoxSpace> actions = DynamicCast<OpenGymBoxSpace>(action);
//   //TODO
//   double split_ratio = 0.0;
//   if (m_isDQN == 0) {
//     Ptr<OpenGymBoxContainer<float> > box = DynamicCast<OpenGymBoxContainer<float> >(action);
//     std::vector<float> actionVector = box->GetData();
//     //split_ratio =  actionVector.at(0); 
//     //setPortProbability allows to set the probability of a new flowlet/flow being assigned to a port, it takes a list of ports with probabilities for each.
//     //it only works in override mode (setOverrideMode(true))

//     m_lastActions = actionVector; // store the last actions for observation

//     congaRoutingHelper.setOverrideMode(true); // XXX TODO verify as should be already set once in dc-sim.cc in DRL mode
//     for (int i = 0; i < m_leafCount; i++) {

//       int actionIndex = i*m_spineCount;

//       // softmax
//       std::vector<double> probs(m_spineCount);
//       double sumExp = 0.0;

//       const double temperature = 1.0;   // tune between 1 and 5

//       for (int k = 0; k < m_spineCount; ++k)
//       {
//           probs[k] = std::exp(temperature * actionVector[actionIndex + k]);
//           sumExp += probs[k];
//       }

//       for (int k = 0; k < m_spineCount; ++k)
//       {
//           probs[k] /= sumExp;
//       }

//       // std::vector<double> probs(m_spineCount);
//       // double sum = 0.0;

//       // for (int k = 0; k < m_spineCount; ++k)
//       // {
//       //     double p = (1.0 + actionVector[actionIndex + k]) / 2.0;

//       //     // Numerical safety
//       //     p = std::max(0.0, std::min(1.0, p));

//       //     probs[k] = p;
//       //     sum += p;
//       // }

//       // // Avoid division by zero
//       // if (sum < 1e-8)
//       // {
//       //     for (int k = 0; k < m_spineCount; ++k)
//       //         probs[k] = 1.0 / m_spineCount;
//       // }
//       // else
//       // {
//       //     for (int k = 0; k < m_spineCount; ++k)
//       //         probs[k] /= sum;
//       // }
//         //! TODO improve and make generic based on number of servers and spine
//         // int actionIndex = i*m_spineCount; // XXX RECHECK
//         // double prob1 = (1.0 + actionVector.at(actionIndex))/2.0;
//         // if (prob1 < 0) prob1 = 0;
//         // if (prob1 > 1) prob1 = 1;
//         // double prob2 = (1.0 + actionVector.at(actionIndex+1))/2.0;
//         // if (prob2 < 0) prob2 = 0;
//         // if (prob2 > 1) prob2 = 1;
//         // double prob3 = (1.0 + actionVector.at(actionIndex+2))/2.0;
//         // if (prob3 < 0) prob3 = 0;
//         // if (prob3 > 1) prob3 = 1;
//         // double prob4 = (1.0 + actionVector.at(actionIndex+3))/2.0;
//         // if (prob4 < 0) prob4 = 0;
//         // if (prob4 > 1) prob4 = 1;

//         PortChance p9 = {9, probs[0]};
//         PortChance p10 = {10, probs[1]};
//         PortChance p11 = {11, probs[2]};
//         PortChance p12 = {12, probs[3]};
//        for (int j = 0; j < m_leafCount; j++) {
//             if (i == j) continue;
//             // int actionIndex = j < i ? i * (m_leafCount-1) + j : i * (m_leafCount - 1) + (j - 1); // XXX RECHECK
//             // double prob = (1.0 + actionVector.at(actionIndex))/2.0;
//             // if (prob < 0) prob = 0;
//             // if (prob > 1) prob = 1;

//           //if (i != j) {
//             /*PortChance p1 = {1, actionVector.at(i*j + 0)};
//             PortChance p2 = {2, actionVector.at(i*j + 1)};
//             PortChance p3 = {3, actionVector.at(i*j + 2)};
//             PortChance p4 = {4, actionVector.at(i*j + 3)};
//             PortChance p5 = {5, actionVector.at(i*j + 4)};
//             PortChance p6 = {6, actionVector.at(i*j + 5)};
//             PortChance p7 = {7, actionVector.at(i*j + 6)};
//             PortChance p8 = {8, actionVector.at(i*j + 7)};*/

//             // PortChance p9 = {9, prob};
//             // PortChance p10 = {10, 1.0 - prob};
            

//             // std::cout << "Execute Action " << i << "->" << j << ": ";
//             // for (int k = 0; k < 1; k++) {
//             //     // std::cout <<" "<< prob;
//             //     std::cout <<" "<< probs[0]<<" "<< probs[1]<<" "<< probs[2]<<" "<< probs[3];
//             // }
//             // std::cout <<std::endl;
//             //std::cout << "Execute Action " << i << "->" << j << std::vector({p1, p2, p3, p4, p5, p6, p7, p8, p9, p10})<< std::endl;
 
//             congaRoutingHelper.setPortProbability(i, j, std::vector({ p9, p10, p11, p12}));
//           //}
//         }
//      }
//   } 
//   else {
//     Ptr<OpenGymDiscreteContainer> discrete = DynamicCast<OpenGymDiscreteContainer>(action);
//     double delta_ratio = m_DQN_actions[discrete->GetValue()];
//     //split_ratio = m_controller->GetRatio();
//     split_ratio = delta_ratio;//split_ratio + delta_ratio;
//     //clip between -1 and 1
//     if (split_ratio < -1.0) split_ratio = -1.0;
//     if (split_ratio > 1.0) split_ratio = 1.0;
//     std::cout << "DQN new ratio: " << delta_ratio << " ";
//   }

//   //m_controller->SetRatio(split_ratio);
   
//   return true;
// }

void
MyGymEnv::SetLeafCount(int leafCount) {
  m_leafCount = leafCount;
}

void
MyGymEnv::SetSpineCount(int spineCount) {
  m_spineCount = spineCount;
}

void
MyGymEnv::SetLinkCount(int linkCount) {
  m_linkCount = linkCount;
}

void
MyGymEnv::SetServerCount(int serverCount) {
  m_serverCount = serverCount;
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

void
MyGymEnv::SetFlowLaunchEndTime(double flowLaunchEndTime)
{
  m_flowLaunchEndTime = flowLaunchEndTime;
}

void
MyGymEnv::SetStopWhenNoTraffic(bool stopWhenNoTraffic)
{
  m_stopWhenNoTraffic = stopWhenNoTraffic;
}

void
MyGymEnv::SetQueueObsAveraging(bool enable, Time sampleInterval)
{
  m_queueAvg = enable;
  m_queueSampleInterval = sampleInterval;
  if (m_queueAvg)
  {
    Simulator::Schedule(m_queueSampleInterval, &MyGymEnv::SampleQueues, this);
  }
}

void
MyGymEnv::SampleQueues()
{
  if (m_queueSum.size() != m_leafQueueDevices.size())
  {
    m_queueSum.assign(m_leafQueueDevices.size(), 0.0);
    m_queueSamples = 0;
  }
  for (size_t qi = 0; qi < m_leafQueueDevices.size(); qi++)
  {
    Ptr<PointToPointNetDevice> p2pDev = DynamicCast<PointToPointNetDevice>(m_leafQueueDevices[qi]);
    if (p2pDev)
    {
      m_queueSum[qi] += (double) p2pDev->GetQueue()->GetNPackets();
    }
  }
  m_queueSamples++;
  if (!m_episodeDone)
  {
    Simulator::Schedule(m_queueSampleInterval, &MyGymEnv::SampleQueues, this);
  }
}

void
MyGymEnv::SetCriticExtras(bool enable)
{
  m_criticExtras = enable;
}

void
MyGymEnv::SetPerDestAction(bool enable)
{
  m_perDestAction = enable;
}

void
MyGymEnv::SetPortLeafPairs(const std::map<uint16_t, std::pair<uint32_t, uint32_t>>& portLeafPairs)
{
  m_portLeafPairs = portLeafPairs;
}

void
MyGymEnv::SetExpectedFlowSizes(const std::map<uint16_t, uint32_t>& expectedFlowSizes)
{
  m_expectedFlowSizes = expectedFlowSizes;
  m_totalExpectedFlows = static_cast<uint32_t>(m_expectedFlowSizes.size());
}

void
MyGymEnv::SetPortSinkMap(const std::map<uint16_t, ApplicationContainer>& portSinkMap)
{
  m_portSinkMap = portSinkMap;
}

void MyGymEnv::SetSimulationTimes(double startTime, double endTime) {
  m_startTime = startTime;
  m_endTime = endTime;
}

uint32_t
MyGymEnv::UpdateFlowCompletionStats()
{
  uint32_t completed = 0;
  uint32_t newlyCompleted = 0;

  for (auto const& kv : m_expectedFlowSizes)
  {
    uint16_t port = kv.first;
    uint32_t expectedBytes = kv.second;

    auto sinkIt = m_portSinkMap.find(port);
    if (sinkIt == m_portSinkMap.end() || sinkIt->second.GetN() == 0)
    {
      continue;
    }

    Ptr<PacketSink> sink = DynamicCast<PacketSink>(sinkIt->second.Get(0));
    if (sink == 0)
    {
      continue;
    }

    if (sink->GetTotalRx() >= expectedBytes)
    {
      completed++;
      if (m_completedPorts.find(port) == m_completedPorts.end())
      {
        newlyCompleted++;
        m_completedPorts.insert(port);
      }
    }
  }

  m_completedExpectedFlows = completed;
  m_newlyCompletedFlows = newlyCompleted;
  return newlyCompleted;
}

bool
MyGymEnv::UpdateEpisodeDone()
{
  if (!m_stopWhenNoTraffic || m_episodeDone)
  {
    return m_episodeDone;
  }

  double now = Simulator::Now().GetSeconds();

  // Do not terminate before the last scheduled flow arrival time.
  if (now < m_flowLaunchEndTime + m_idleGrace.GetSeconds())
  {
    return false;
  }

  if (m_expectedFlowSizes.empty())
  {
    return false;
  }


  UpdateFlowCompletionStats();
  m_episodeDone = (m_completedExpectedFlows == m_expectedFlowSizes.size());

  if (m_episodeDone)
  {
    m_finishTime = now;
    NS_LOG_UNCOND ("All expected flows completed at " << now
                  << "s: " << m_completedExpectedFlows << "/"
                  << m_expectedFlowSizes.size());
  }

  return m_episodeDone;
  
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
  //! TODO need to review this method as several metrics are either not used or miscalculated. 
  // Currently tests where made with throughput as the primary reward.
  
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
  double aggregate_log_throughput = 0;
  uint32_t aggregate_rxPackets = 0;
  uint32_t aggregate_txPackets = 0;
  double aggregate_link_util = 0;
  uint32_t background_bits = 0;
  int demand_flows = 0.0;

  int number_flows = 0;
  int unfinished_flows = 0;
  int total_departures = 0;
  m_pairUnfinished.assign(static_cast<size_t>(m_leafCount * (m_leafCount - 1)), 0);

  m_sum_demand_satisfaction = 0;

  m_newlyCompletedFlows = 0;
  // Collect specific data for each flow of the semi-simulation
  for (auto it = stats.begin(); it != stats.end(); ++it) {
    
    Ipv4FlowClassifier::FiveTuple fiveTuple = classifier->FindFlow(it->first); 
    uint32_t rxPackets = it->second.rxPackets - lastStats[it->first].rxPackets;
    uint32_t txPackets = it->second.txPackets - lastStats[it->first].txPackets;

    // NS_LOG_INFO ("   ****** Port : " << fiveTuple.destinationPort);

    //focus only on active flows by checking rxPackets delta from the last time. 
    // But sometimes they can be 0 even for active flows.
    if (1) {

      // do not include flows created by ns3 (ACK) or reverse traffic (destination port > 39000) as they can be misclassified and distort the stats.
      if (fiveTuple.destinationPort > 39000 || fiveTuple.destinationPort < 10000) {
        // NS_LOG_INFO ("Skipping reverse traffic");
        continue;
      }

      // Count every started flow that has not delivered all its bytes, including
      // flows that received nothing during this step (e.g. waiting on a retransmission timeout).
      auto expectedIt = m_expectedFlowSizes.find(fiveTuple.destinationPort);
      auto sinkIt = m_portSinkMap.find(fiveTuple.destinationPort);
      if (expectedIt != m_expectedFlowSizes.end() && sinkIt != m_portSinkMap.end() && sinkIt->second.GetN() > 0)
      {
        Ptr<PacketSink> sink = DynamicCast<PacketSink>(sinkIt->second.Get(0));
        if (sink && sink->GetTotalRx() < expectedIt->second)
        {
          unfinished_flows++;
          auto pairIt = m_portLeafPairs.find(fiveTuple.destinationPort);
          uint32_t nLeaf = static_cast<uint32_t>(m_leafCount);
          if (pairIt != m_portLeafPairs.end() && pairIt->second.first != pairIt->second.second
              && pairIt->second.first < nLeaf && pairIt->second.second < nLeaf)
          {
            uint32_t s = pairIt->second.first, d = pairIt->second.second;
            m_pairUnfinished[s * (nLeaf - 1) + (d < s ? d : d - 1)]++;
          }
        }
      }
     
     if (txPackets != 0) 
      aggregate_txPackets += txPackets;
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
      double throughputMbps =
        std::max(throughput / 1e6, 1e-3);
      aggregate_throughput += throughput;
      aggregate_log_throughput += log(throughputMbps);
      //std::cout<< it->second.rxBytes <<" "<< lastStats[it->first].rxBytes<<" ";
      m_sum_demand_satisfaction += CalculateUtility(fiveTuple.destinationPort, step_size, (it->second.rxBytes - lastStats[it->first].rxBytes) * 8.0, cbrDataRateBps); // XXX this is not correct as flows do not have constant bitrate
      
  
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
  if (aggregate_txPackets == 0) aggregate_txPackets = 1;
  aggregate_jitter = aggregate_jitter/aggregate_rxPackets;
  aggregate_latency = aggregate_latency/aggregate_rxPackets;
  aggregate_lostPackets = aggregate_lostPackets;
  aggregate_throughput = aggregate_throughput;

  m_total_throughput += aggregate_throughput;
  m_total_perflow_throughput += number_flows > 0 ? aggregate_throughput / number_flows : 0.0;
  m_total_log_throughput += aggregate_log_throughput;

  m_stats_count++;
  
  double total_remaining_flows = ((500.0/552.0)*m_load/cbrDataRateBps);
  // Display in real time the data
  //std::cout << "Flow " << " (" << t.sourceAddress << " -> " << t.destinationAddress << ")\n";
  std::cout << "  Overall Latency: " << aggregate_latency << std::endl;
  std::cout << "  Overall Jitter: " << aggregate_jitter << std::endl;
  std::cout << "  Overall Lost Packets: " << aggregate_lostPackets << std::endl;
  std::cout << "  Overall Throughput: " << aggregate_throughput << std::endl;
  std::cout << "  Overall  Number flows (remaining): " << number_flows << "(" <<total_remaining_flows<<")"<< std::endl;
  std::cout << "  Overall  rx Packets: " << aggregate_rxPackets << std::endl;
  // std::cout << "  +++Arrivals: " << m_recent_arrivals << std::endl;
  // std::cout << "  ---Departures: " << m_recent_departures << std::endl;
  
  ns3::Time currentTime = Simulator::Now();
  std::cout << "Demand Flows: "<< demand_flows<< " Demand Satisfaction: "<< m_sum_demand_satisfaction <<std::endl;
  std::cout << "Getflowstats Time: " << currentTime << std::endl;

  //store last stats to get delta if needed.
  lastStats = stats;

  // Track flow completions for the completion bonus and early termination.
  UpdateFlowCompletionStats();
  UpdateEpisodeDone();
  
  //env->m_latency = aggregate_latency;
  //env->m_jitter = aggregate_jitter;
  //env->m_lostPackets = aggregate_lostPackets;
  //m_latency =  aggregate_latency;
  
  m_latency = aggregate_latency/1000000000.0;
  m_jitter = aggregate_jitter/1000000000.0;
  // if (aggregate_rxPackets == 0) m_lostPackets = 0.0;
  if (aggregate_txPackets == 0) m_lostPackets = 0.0;
  // else m_lostPackets = (double) aggregate_lostPackets/(double)aggregate_rxPackets;
  else m_lostPackets = (double) aggregate_lostPackets/(double)aggregate_txPackets;
  m_unfinishedFlows = unfinished_flows;  // the reward (GetReward), the "unfinished" info field and the critic extra
  std::cout << "load:"<< m_load << std::endl;
  std::cout << "actual ratio:"<< m_ratio_actual << std::endl;

  //std::cout << "NETSTATS:"<< seed <<","<<m_sum_demand_satisfaction<<","<<m_latency<<","<<m_lostPackets  <<","<< m_mpls_latency <<","<< m_mpls_loss <<","<<m_internet_latency  <<","<<m_internet_loss <<","<<background_bits  << ","<< aggregate_throughput << std::endl;
  
}

} // ns3 namespace
