/* -*- Mode:C++; c-file-style:"gnu"; indent-tabs-mode:nil; -*- */
#ifndef IPV4_CONGA_ROUTING_H
#define IPV4_CONGA_ROUTING_H

#include "ns3/ipv4-routing-protocol.h"
#include "ns3/ipv4-route.h"
#include "ns3/object.h"
#include "ns3/packet.h"
#include "ns3/ipv4-header.h"
#include "ns3/data-rate.h"
#include "ns3/nstime.h"
#include "ns3/event-id.h"

#include <map>
#include <vector>

namespace ns3 {

struct Flowlet {
  uint32_t port;
  Time activeTime;
};

struct FeedbackInfo {
  uint32_t ce;
  bool change;
  Time updateTime;
};

struct CongaRouteEntry {
  Ipv4Address network;
  Ipv4Mask networkMask;
  uint32_t port;
};

// represents a port; and the probability that the packet will be routed throught it
struct PortChance {
  int port;
  double proba; // between 0 and 1
};
class Ipv4CongaRouting : public Ipv4RoutingProtocol
{
public:

  static TypeId GetTypeId();
  
  Ipv4CongaRouting ();
  ~Ipv4CongaRouting ();

  void SetLeafId (uint32_t leafId);

  void SetAlpha (double alpha);

  void SetTDre (Time time);

  void SetLoggingRate (Time time);

  void SetLoggingName (std::string name);

  void SetLinkCapacity (DataRate dataRate);

  void SetLinkCapacity (uint32_t interface, DataRate dataRate);

  void SetQ (uint32_t q);

  void SetFlowletTimeout (Time timeout);

  void AddAddressToLeafIdMap (Ipv4Address addr, uint32_t leafId);

  void AddRoute (Ipv4Address network, Ipv4Mask networkMask, uint32_t port);

  void InitCongestion (uint32_t destLeafId, uint32_t port, uint32_t congestion);

  void EnableEcmpMode ();
  std::map<uint32_t, std::map<uint32_t, std::pair<Time, uint32_t>>>* getToTable();

  void setPrintToTable(bool set);
  void setPrintFromTable(bool set);
  bool isLeaf();

  int getLeafId(); // returns -1 if switch is not a leaf
  void setOverrideMode(bool set);
  bool isOverrideMode();
  // set the probability of a new flowlet being assigned to a port
  bool setPortProbability(int dstLeaf, std::vector<PortChance> probabilities);
  std::map<uint32_t, std::vector<PortChance>> getPortProbabilities();
  
  void EnableLogging ();
  
  /* Inherit From Ipv4RoutingProtocol */
  Ptr<Ipv4Route> RouteOutput (Ptr<Packet> p, const Ipv4Header &header, Ptr<NetDevice> oif, Socket::SocketErrno &sockerr);
  bool RouteInput(Ptr<const Packet> p,
                    const Ipv4Header& header,
                    Ptr<const NetDevice> idev,
                    const UnicastForwardCallback& ucb,
                    const MulticastForwardCallback& mcb,
                    const LocalDeliverCallback& lcb,
                    const ErrorCallback& ecb);
                    
  void SetIpv4 (Ptr<Ipv4> ipv4);
  void NotifyInterfaceUp (uint32_t interface);
  void NotifyInterfaceDown (uint32_t interface);
  void NotifyAddAddress (uint32_t interface, Ipv4InterfaceAddress address);
  void NotifyRemoveAddress (uint32_t interface, Ipv4InterfaceAddress address);
  void PrintRoutingTable(Ptr<OutputStreamWrapper> stream,
                           Time::Unit unit = Time::S) const override;
  void DoDispose (void);

private:

  // ------ Parameters ------
  // If set to true, conga will route packet based on a probability table
  bool m_override_mode;

  // Used to determine whether this switch is leaf switch
  bool m_isLeaf;
  uint32_t m_leafId;

  // DRE algorithm related parameters
  Time m_tdre;
  double m_alpha;

  // Link capacity used to quantizing X

  DataRate m_C;

  std::map<uint32_t, DataRate> m_Cs;

  // Quantizing bits
  uint32_t m_Q;

  Time m_agingTime;

  // Flowlet Timeout
  Time m_flowletTimeout;

  // Dev use
  bool m_ecmpMode;

  // ------ Variables ------
  // Used to maintain the round robin
  unsigned long m_feedbackIndex;

  // Dre Event ID
  EventId m_dreEvent;

  // loggin Event ID
  EventId m_loggingEvent;
  Time m_loggingRate;
  bool m_enableLogging;
  std::string m_loggingName;
  std::ofstream logfile;

  // Metric aging event
  EventId m_agingEvent;

  // Ipv4 associated with this router
  Ptr<Ipv4> m_ipv4;


  // Route table
  std::vector<CongaRouteEntry> m_routeEntryList;

  // Ip and leaf switch map,
  // used to determine the which leaf switch the packet would go through
  std::map<Ipv4Address, uint32_t> m_ipLeafIdMap;

  // Congestion To Leaf Table
  std::map<uint32_t, std::map<uint32_t, std::pair<Time, uint32_t> > > m_congaToLeafTable;

  // Congestion From Leaf Table
  std::map<uint32_t, std::map<uint32_t, FeedbackInfo> > m_congaFromLeafTable;

  // Flowlet Table
  std::map<uint32_t, Flowlet *> m_flowletTable;

  // port probabilities, only used in override mode
  // each dest leaf can contain a vector of probabilites
  // map dst leaf -> list of port with probabilities for each
  std::map<uint32_t, std::vector<PortChance>> m_portProbas;
  // Parameters
  // DRE
  std::map<uint32_t, uint32_t> m_XMap;

  // ------ Functions ------
  // DRE algorithm
  uint32_t UpdateLocalDre (const Ipv4Header &header, Ptr<Packet> packet, uint32_t path);

  void DreEvent();
  void LoggingEvent ();

  void DEBUG_AgingEvent_old (bool dryRun);

  void AgingEvent ();

  // Quantizing X to metrics degree
  // X is bytes here and we quantizing it to 0 - 2^Q
  uint32_t QuantizingX (uint32_t interface, uint32_t X);

  std::vector<CongaRouteEntry> LookupCongaRouteEntries (Ipv4Address dest);

  Ptr<Ipv4Route> ConstructIpv4Route (uint32_t port, Ipv4Address destAddress);

  // Debug use
  void PrintCongaToLeafTable ();
  void PrintCongaFromLeafTable ();
  void PrintFlowletTable ();
  void PrintDreTable ();
};

}

#endif /* CONGA_ROUTING_H */

