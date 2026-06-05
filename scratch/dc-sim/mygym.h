#ifndef MY_GYM_ENTITY_H
#define MY_GYM_ENTITY_H

#include "ns3/stats-module.h"
#include "ns3/opengym-module.h"
#include "ns3/flow-monitor-module.h"

#include "ns3/flow-monitor-helper.h"
#include <map>
#include <utility>
//class Controller;

#include "ns3/applications-module.h"
#include <set>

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
  
  void SetLeafCount(int leafCount);
  void SetSpineCount(int spineCount);
  void SetLinkCount(int linkCount);

  void AddQueueDevice(Ptr<NetDevice> device);

  void SetFlowLaunchEndTime(double flowLaunchEndTime);
  void SetStopWhenNoTraffic(bool stopWhenNoTraffic);
  void SetExpectedFlowSizes(const std::map<uint16_t, uint32_t>& expectedFlowSizes);
  void SetPortSinkMap(const std::map<uint16_t, ApplicationContainer>& portSinkMap);
  void SetSimulationTimes(double startTime, double endTime);
  void SetRewardShaping(double activeStepPenalty,
                        double completionBonusWeight,
                        double terminalMakespanWeight);
  uint32_t UpdateFlowCompletionStats();
  bool UpdateEpisodeDone();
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

  double m_total_throughput = 0;
  double m_total_log_throughput = 0;
  double m_total_perflow_throughput = 0;
  int m_stats_count = 0;

  std::vector<float> m_lastActions;
  std::vector<Ptr<NetDevice>> m_leafQueueDevices;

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
  int m_leafCount = 0;
  int m_spineCount = 0;
  int m_linkCount = 0;
  //DQN accepts only discrete actions
  int m_isDQN = 0;
  std::vector<float> m_DQN_actions = {-1.0, -0.8, -0.5, -0.4, -0.3, -0.2, -0.1, -0.05, 0, 0.05, 0.1, 0.2, 0.3, 0.4, 0.5, 0.8, 1.0,};
  FlowMonitor::FlowStatsContainer lastStats;
  std::map<int, std::pair<double, double>> m_flows;
  std::ofstream per_flow_stats_file;

  bool m_episodeDone = false;
  bool m_stopWhenNoTraffic = true;

  bool m_terminalRewardGiven = false;
  double m_startTime = 0.0;
  double m_endTime = 60.0;
  double m_finishTime = 0.0;
  std::set<uint16_t> m_completedPorts;

  double m_flowLaunchEndTime = 0.0;
  Time m_idleGrace = Seconds(0.01);
  std::map<uint16_t, uint32_t> m_expectedFlowSizes;
  std::map<uint16_t, ApplicationContainer> m_portSinkMap;
  uint32_t m_completedExpectedFlows = 0;

  uint32_t m_totalExpectedFlows = 0;
  uint32_t m_newlyCompletedFlows = 0;

  // Reward shaping. 
  // these defaults are deliberately small.
  double m_activeStepPenalty = 0.005;
  double m_completionBonusWeight = 0.5;
  double m_terminalMakespanWeight = 0.25;
};

}


#endif // MY_GYM_ENTITY_H