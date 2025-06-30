#ifndef MY_GYM_ENTITY_H
#define MY_GYM_ENTITY_H

#include "ns3/stats-module.h"
#include "ns3/opengym-module.h"
#include "ns3/flow-monitor-module.h"

#include "ns3/flow-monitor-helper.h"
#include <map>
#include <utility>
//class Controller;
namespace ns3 {

class Node;
class WifiMacQueue;
class Packet;

enum MyRewardType {
  loss = 0,
  delay,
  throughput,
  satisfaction,
  delayloss,
  delaylossload,
  diff
};

class MyGymEnv : public OpenGymEnv
{
public:
  MyGymEnv ();
  MyGymEnv (Time stepTime);
  virtual ~MyGymEnv ();
  static TypeId GetTypeId (void);
  virtual void DoDispose ();

  Ptr<OpenGymSpace> GetActionSpace();
  Ptr<OpenGymSpace> GetObservationSpace();
  bool GetGameOver();
  Ptr<OpenGymDataContainer> GetObservation();
  float GetReward();
  std::string GetExtraInfo();
  bool ExecuteActions(Ptr<OpenGymDataContainer> action);
  void ExecuteSrActions(Ptr<OpenGymDataContainer> action, uint32_t node_id);
  void ExecuteSrActions(Ptr<OpenGymDataContainer> action);
  // the function has to be static to work with MakeBoundCallback
  // that is why we pass pointer to MyGymEnv instance to be able to store the context (node, etc)
  //static 
  void GetFlowStatistics(Ptr<MyGymEnv> entity);
  void addFlow(int dst_port, double start_time, double end_time) {
    m_flows[dst_port] = std::make_pair(start_time, end_time);
  }
  void saveGenLoad(double load) {
    m_gen_load = load;
  }
  bool CheckIfReady();
  void ClearObs();
  void SetFlowMonitor(Ptr<FlowMonitor> flowMonitor);
  void SetFlowClassifier(Ptr<FlowClassifier> flowClassifier);
  void SetCongaRoutingHelper(Ptr<FlowClassifier> flowClassifier);
 
private:
  void ScheduleNextStateRead();
  double CalculateUtility(int dst_port, double step_size, double rx_data, double demand_rate);
  
  Time m_interval = Seconds(0.1);
  Ptr<Node> m_currentNode;
  uint64_t m_rxPktNum;
  Ptr<FlowMonitor> m_flowMonitor;
  std::vector< Ptr<FlowProbe> > m_flowProbes;
  Ptr<FlowClassifier> m_flowClassifier;
  //Ipv4CongaRoutingHelper m_congaRoutingHelper;
  double m_latency;
  double m_jitter;
  double m_lostPackets;
  double m_throughput;
  double m_throughput_norm;
  double m_link_util;
  double m_load;
  double m_ratio_actual; 
  double m_sum_reward = 0.0;
  double m_gen_load = 0.0;
  int m_recent_departures = 0;
  int m_recent_arrivals = 0;
  int m_last_number_flows = 0;
  int m_last_total_departures = 0;
  double m_sum_demand_satisfaction = 0;
  //DQN accepts only discrete actions
  int m_isDQN = 0;
  std::vector<float> m_DQN_actions = {-1.0, -0.8, -0.5, -0.4, -0.3, -0.2, -0.1, -0.05, 0, 0.05, 0.1, 0.2, 0.3, 0.4, 0.5, 0.8, 1.0,};
  FlowMonitor::FlowStatsContainer lastStats;
  std::map<int, std::pair<double, double>> m_flows;
  std::ofstream per_flow_stats_file;
};

}


#endif // MY_GYM_ENTITY_H