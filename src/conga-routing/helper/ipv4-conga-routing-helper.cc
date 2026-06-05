/* -*- Mode:C++; c-file-style:"gnu"; indent-tabs-mode:nil; -*- */

#include "ipv4-conga-routing-helper.h"
#include "ns3/log.h"

namespace ns3 {

NS_LOG_COMPONENT_DEFINE("Ipv4CongaRoutingHelper");

std::vector<Ptr<Ipv4CongaRouting>> allRoutings;
Ipv4CongaRoutingHelper::Ipv4CongaRoutingHelper ()
{

}

Ipv4CongaRoutingHelper::Ipv4CongaRoutingHelper (const Ipv4CongaRoutingHelper&)
{

}
  
Ipv4CongaRoutingHelper* 
Ipv4CongaRoutingHelper::Copy (void) const
{
  return new Ipv4CongaRoutingHelper (*this); 
}
  
Ptr<Ipv4RoutingProtocol>
Ipv4CongaRoutingHelper::Create (Ptr<Node> node) const
{
  Ptr<Ipv4CongaRouting> congaRouting = CreateObject<Ipv4CongaRouting> ();
	allRoutings.push_back(congaRouting);
  return congaRouting;
}

Ptr<Ipv4CongaRouting>
Ipv4CongaRoutingHelper::GetCongaRouting (Ptr<Ipv4> ipv4)
{
  Ptr<Ipv4RoutingProtocol> ipv4rp = ipv4->GetRoutingProtocol ();
  if (DynamicCast<Ipv4CongaRouting> (ipv4rp))
  {
    NS_LOG_LOGIC ("Ipv4CongaRouting found as the main IPv4 routing protocol");
    return DynamicCast<Ipv4CongaRouting> (ipv4rp); 
  }
  return 0;
}

int getRoutingByLeafId(int leafId) {
	for (int i = 0; i < (int) allRoutings.size(); i++) {
		if (allRoutings[i]->getLeafId() == leafId) {
			return i;
		}
	}
	return -1;
}

bool
Ipv4CongaRoutingHelper::setPortProbability(int srcLeaf, int dstLeaf, std::vector<PortChance> probabilities) {
	int srcIndex = getRoutingByLeafId(srcLeaf);
	int dstIndex = getRoutingByLeafId(dstLeaf);
	if (srcIndex == -1 || dstIndex == -1) {
		return false;
	}
	auto leaf = allRoutings[srcIndex];
	NS_LOG_INFO("Leaf id is " << leaf->getLeafId());
	if (!leaf->isLeaf()) {
		return false;
	}
	leaf->setPortProbability(dstLeaf, probabilities);
	return true;
}

std::map<int, std::map<uint32_t, std::vector<PortChance>>>
Ipv4CongaRoutingHelper::getAllLeafPortProbabilities() {

	NS_LOG_LOGIC("\n\n");
	std::map<int, std::map<uint32_t, std::vector<PortChance>>> allProbas; // map leaf src id -> port probas per destination
	for (auto routing : allRoutings) {
			int srcLeafId = routing->getLeafId();
			if (srcLeafId == -1) { // its a spine, skip
				continue;
			}
			allProbas[srcLeafId] = routing->getPortProbabilities();
	}
	return allProbas;
}

void 
Ipv4CongaRoutingHelper::setOverrideMode(bool set) {
	for (auto routing : allRoutings) {
			if (routing->isLeaf())  {
				NS_LOG_INFO("Enabling override mode for leaf " << routing->getLeafId());
				routing->setOverrideMode(true);
			}
	}
}

bool
Ipv4CongaRoutingHelper::getLeafCongestionTable(int srcLeaf, int dstLeaf, std::map<int, CongestionInfo> &congestionTable) {	
	// get the TO table of the switch
	int srcIndex = getRoutingByLeafId(srcLeaf);
	if (srcIndex == -1) return false;
	
	Ptr<Ipv4CongaRouting> leafConga = allRoutings[srcIndex];
	std::map<uint32_t, std::map<uint32_t, std::pair<Time, uint32_t>>>* leafToTable = leafConga->getToTable();
	if (!leafToTable->count(dstLeaf)) {
			return true; // no entries in the table
	}
	// copy the TO table into the congestionTable parameter
	for (auto itPorts = (*leafToTable)[dstLeaf].begin(); itPorts != (*leafToTable)[dstLeaf].end(); ++itPorts) {
			CongestionInfo con;
			con.CE =  itPorts->second.second;
			con.lastUpdated = itPorts->second.first;
			congestionTable[itPorts->first] = con;
	}
	return true;
}
std::map<int, std::map<int, std::map<int, CongestionInfo>>>
Ipv4CongaRoutingHelper::getAllCongestionTables() {
	NS_LOG_LOGIC("\n\n");
	std::map<int, std::map<int, std::map<int, CongestionInfo>>> allCongestion; // map leaf src id -> leaf dst id -> port -> Congestion
	for (auto routing : allRoutings) {
			int srcLeafId = routing->getLeafId();
			if (srcLeafId == -1) { // its a spine, skip
				continue;
			}
			NS_LOG_LOGIC("###### src : " << srcLeafId);
			std::map<int, std::map<int, CongestionInfo>> dstTable; // leaf dst id -> port -> Congestion
			auto leafToTable = routing->getToTable();
			for (auto dstLeafIt = leafToTable->begin(); dstLeafIt != leafToTable->end(); ++dstLeafIt) {
				int dstLeafId = dstLeafIt->first;
				NS_LOG_LOGIC("	-- dst : " << dstLeafId); 
				std::map<int, CongestionInfo> congestionTable; // port -> congestion
				for (auto congIt = dstLeafIt->second.begin(); congIt != dstLeafIt->second.end(); ++congIt) {
						int port = congIt->first;
						NS_LOG_LOGIC("		p " << port << ", ce:" << congIt->second.second);
						CongestionInfo con;
						con.CE = congIt->second.second;
						con.lastUpdated = congIt->second.first;
						congestionTable[port] = con;
				}
				dstTable[dstLeafId] = congestionTable;
			}
			allCongestion[srcLeafId] = dstTable;
	}
	return allCongestion;
}
}
