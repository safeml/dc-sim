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
  void SetServerCount(int serverCount);

  void AddQueueDevice(Ptr<NetDevice> device);

  void SetFlowLaunchEndTime(double flowLaunchEndTime);
  void SetStopWhenNoTraffic(bool stopWhenNoTraffic);
  void SetExpectedFlowSizes(const std::map<uint16_t, uint32_t>& expectedFlowSizes);
  void SetPortSinkMap(const std::map<uint16_t, ApplicationContainer>& portSinkMap);
  void SetSimulationTimes(double startTime, double endTime);
  uint32_t UpdateFlowCompletionStats();
  bool UpdateEpisodeDone();
  void SetQueueObsAveraging(bool enable, Time sampleInterval);
  void SetCriticExtras(bool enable);
  void SetPerDestAction(bool enable);
  // flow port -> (source leaf, destination leaf), for the per-pair unfinished-flow counts in GetExtraInfo
  void SetPortLeafPairs(const std::map<uint16_t, std::pair<uint32_t, uint32_t>>& portLeafPairs);
  uint32_t ActionSize() const { return m_perDestAction ? m_leafCount * (m_leafCount - 1) * m_spineCount : m_leafCount * m_spineCount; }
  // Leaf interface of uplink `link` to `spine`: interface 0 is the loopback and the servers come first (1..serverCount)
  int UplinkPort(int spine, int link) const { return m_serverCount + 1 + spine * m_linkCount + link; }
private:
  void ScheduleNextStateRead();
  void SampleQueues();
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

  double m_total_throughput = 0;
  double m_total_log_throughput = 0;
  double m_total_perflow_throughput = 0;
  int m_stats_count = 0;

  std::vector<float> m_lastActions;
  std::vector<Ptr<NetDevice>> m_leafQueueDevices;

  // Queue observation averaged over the step (optional), see SetQueueObsAveraging
  bool m_queueAvg = false;
  Time m_queueSampleInterval = MilliSeconds(10);
  std::vector<double> m_queueSum;
  uint32_t m_queueSamples = 0;

  // Critic-only observation extras appended at the end: [m_gen_load, m_unfinishedFlows/100]
  bool m_criticExtras = false;
  bool m_perDestAction = false;  // action is one split per (source leaf, destination leaf) instead of per source leaf
  int m_unfinishedFlows = 0;
  // unfinished flows per (source leaf, destination leaf != source), index i*(L-1)+jj as in the per-destination action
  std::vector<int> m_pairUnfinished;
  std::map<uint16_t, std::pair<uint32_t, uint32_t>> m_portLeafPairs;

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
  int m_serverCount = 8;
  //DQN accepts only discrete actions
  int m_isDQN = 0;
  std::vector<float> m_DQN_actions = {-1.0, -0.8, -0.5, -0.4, -0.3, -0.2, -0.1, -0.05, 0, 0.05, 0.1, 0.2, 0.3, 0.4, 0.5, 0.8, 1.0,};
  FlowMonitor::FlowStatsContainer lastStats;
  std::map<int, std::pair<double, double>> m_flows;
  std::ofstream per_flow_stats_file;

  bool m_episodeDone = false;
  bool m_stopWhenNoTraffic = true;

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
};

}


#endif // MY_GYM_ENTITY_H