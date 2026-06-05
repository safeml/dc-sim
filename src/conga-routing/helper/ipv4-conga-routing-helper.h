/* -*- Mode:C++; c-file-style:"gnu"; indent-tabs-mode:nil; -*- */
#ifndef IPV4_CONGA_ROUTING_HELPER_H
#define IPV4_CONGA_ROUTING_HELPER_H

#include "ns3/node-container.h"
#include "ns3/ipv4-conga-routing.h"
#include "ns3/ipv4-routing-helper.h"
#include <map>
#include <vector>

namespace ns3 {
struct CongestionInfo {
				int CE; // extent of congestion.
				Time lastUpdated;
		};
class Ipv4CongaRoutingHelper : public Ipv4RoutingHelper
{
public:
  Ipv4CongaRoutingHelper ();
  Ipv4CongaRoutingHelper (const Ipv4CongaRoutingHelper&);
  
  Ipv4CongaRoutingHelper* Copy (void) const;
  Ptr<Ipv4CongaRouting> GetCongaRouting (Ptr<Ipv4> ipv4);
  
  virtual Ptr<Ipv4RoutingProtocol> Create (Ptr<Node> node) const;
	  /* Get conga metric table for a leaf 
	 * 
	 * congestionTable : map of port -> congestion metric
	 * 
	 * return false if source leaf is invalid
	 * 	
	 * */
	bool getLeafCongestionTable(int srcLeaf, int dstLeaf, std::map<int, CongestionInfo> &congestionTable);

	/*
	 * Get the conga metrics of ALL leaf switches
	 
	 * returns a Map of leaf src -> leaf dst -> port -> congestion metric

	 * 
	* */
	std::map<int, std::map<int, std::map<int, CongestionInfo>>> getAllCongestionTables(); 

  /* 
   * Set the probability of a new flowlet being assigned to a port

   return false if a leaf id is invalid
  * */
  bool setPortProbability(int srcLeaf, int dstLeaf, std::vector<PortChance> probabilities);
  std::map<int, std::map<uint32_t, std::vector<PortChance>>> getAllLeafPortProbabilities();
	/*
		Set override mode of all conga leaf switches created with this helper
	*/
  void setOverrideMode(bool set);
  bool isOverrideMode();
};

}

#endif /* IPV4_CONGA_ROUTING_HELPER_H */

