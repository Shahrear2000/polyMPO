#include <Kokkos_Core.hpp>
#include "pmpo_utils.hpp"
#include "pmpo_MPMesh.hpp"
#include "pmpo_wachspressBasis.hpp"
#include "pmpo_const_relation.hpp"

namespace polyMPO{

void printVTP_mesh(MPMesh& mpMesh, int printVTPIndex=-1);

void MPMesh::calculateStrain(){
  auto MPsPosition = p_MPs->getPositions();
  auto MPsBasis = p_MPs->getData<MPF_Basis_Vals>();
  auto MPsBasisGrads = p_MPs->getData<MPF_Basis_Grad_Vals>();
  auto MPsAppID = p_MPs->getData<MPF_MP_APP_ID>();
  auto MPsStrainRate = p_MPs->getData<MPF_Strain_Rate>();
  auto MPsArea       = p_MPs->getData<polyMPO::MPF_Area>();
  //Mesh Fields
  auto tanLatVertexRotatedOverRadius = p_mesh->getMeshField<MeshF_TanLatVertexRotatedOverRadius>();
  auto elm2VtxConn = p_mesh->getElm2VtxConn();
  auto velField = p_mesh->getMeshField<MeshF_Vel>();
  auto solveStress = p_mesh->getMeshField<polyMPO::MeshF_SolveStress>();
  auto elasticTimeStep = p_mesh->getElasticTimeStep();

  auto setMPStrainRate = PS_LAMBDA(const int& elm, const int& mp, const int& mask){
    if(mask){

      if(solveStress(elm)==0){
        MPsStrainRate(mp, 0) =  0.0;
        MPsStrainRate(mp, 1) =  0.0;
        MPsStrainRate(mp, 2) =  0.0;
        return;
      }

      int numVtx = elm2VtxConn(elm,0);

      double v11 = 0.0;
      double v12 = 0.0;
      double v21 = 0.0;
      double v22 = 0.0;
      double uTanOverR = 0.0;
      double vTanOverR = 0.0;

      for (int i = 0; i < numVtx; i++){
        int iVertex = elm2VtxConn(elm, i+1)-1;
        v11 = v11 + MPsBasisGrads(mp, i*2 + 0) * velField(iVertex, 0);
        v12 = v12 + MPsBasisGrads(mp, i*2 + 1) * velField(iVertex, 0);
        v21 = v21 + MPsBasisGrads(mp, i*2 + 0) * velField(iVertex, 1);
        v22 = v22 + MPsBasisGrads(mp, i*2 + 1) * velField(iVertex, 1);
        uTanOverR = uTanOverR + MPsBasis(mp, i) * tanLatVertexRotatedOverRadius(iVertex, 0) * velField(iVertex, 0);
        vTanOverR = vTanOverR + MPsBasis(mp, i) * tanLatVertexRotatedOverRadius(iVertex, 0) * velField(iVertex, 1);
      }

      MPsStrainRate(mp, 0) =  v11 - vTanOverR;
      MPsStrainRate(mp, 1) =  v22;
      MPsStrainRate(mp, 2) =  0.5*(v12 + v21 + uTanOverR);

      MPsArea(mp, 0) = MPsArea(mp, 0) * exp((v11+v22-vTanOverR)*elasticTimeStep);
    }
  };
  p_MPs->parallel_for(setMPStrainRate, "setMPStrainRate");
}

void MPMesh::calculateStress(const int constitutive_relation){
  //MeshFields  
  auto solveStress = p_mesh->getMeshField<polyMPO::MeshF_SolveStress>();
  auto elasticTimeStep = p_mesh->getElasticTimeStep();
  auto dynamicTimeStep = p_mesh->getDynamicTimeStep();
  auto dampingTimescale = polyMPO::dampingTimescaleParameter * dynamicTimeStep;
  //MPFields
  auto MPsAppID       = p_MPs->getData<MPF_MP_APP_ID>();
  auto MPsStrainRate  = p_MPs->getData<MPF_Strain_Rate>();
  auto MPsStress      = p_MPs->getData<MPF_Stress>();
  auto MPsArea        = p_MPs->getData<polyMPO::MPF_Area>();
  auto MPsIcePressure = p_MPs->getData<polyMPO::MPF_IcePressure>();
  auto MPsRepPressure = p_MPs->getData<polyMPO::MPF_ReplacementPressure>();

  auto setMPStress = PS_LAMBDA(const int& elm, const int& mp, const int& mask){
    if(mask){
      Vec3d strain_rate (MPsStrainRate(mp, 0), MPsStrainRate(mp, 1), MPsStrainRate(mp, 2));
      Vec3d stress(MPsStress(mp, 0), MPsStress(mp, 1), MPsStress(mp, 2));
      double rep_pressure=MPsRepPressure(mp,0);

      if (constitutive_relation == 1)
        constitutive_evp(strain_rate, stress, MPsIcePressure(mp,0), rep_pressure, MPsArea(mp,0), elasticTimeStep, dampingTimescale);
      else if(constitutive_relation == 3)
        constitutive_linear(strain_rate, stress);

      for (int m=0 ; m<3; m++)
        MPsStress(mp, m) = stress[m]*solveStress(elm);
      MPsRepPressure(mp,0)=rep_pressure;
    }
  };
  p_MPs->parallel_for(setMPStress, "setMPStress");
}

void MPMesh::calculateIceStrength(const int mode, const int kstrength, const int krdgPartic,
                                  const int krdgRedist, const double Pstar, const double Cstar,
                                  const double Cf, const double Cp, const double muRdg,
                                  const double puny){
  Kokkos::Timer timer;
  int self;
  MPI_Comm comm = p_MPs->getMPIComm();
  MPI_Comm_rank(comm, &self);

  const IceStrengthParams params{mode, kstrength, krdgPartic, krdgRedist, Pstar, Cstar, Cf, Cp, muRdg, puny};
  //MeshFields
  auto solveStress      = p_mesh->getMeshField<polyMPO::MeshF_SolveStress>();
  //MPFields
  auto MPsIcePressure   = p_MPs->getData<polyMPO::MPF_IcePressure>();
  auto MPsIceAreaCat    = p_MPs->getData<polyMPO::MPF_IceAreaCategory>();
  auto MPsIceVolumeCat  = p_MPs->getData<polyMPO::MPF_IceVolumeCategory>();

  auto setMPIceStrength = PS_LAMBDA(const int& elm, const int& mp, const int& mask){
    if(mask){
      double aicen[nIceCategories], vicen[nIceCategories];
      for(int n=0; n<nIceCategories; n++){
        aicen[n] = MPsIceAreaCat(mp, n);
        vicen[n] = MPsIceVolumeCat(mp, n);
      }
      MPsIcePressure(mp, 0) = iceStrengthMP<nIceCategories>(solveStress(elm), aicen, vicen, params);
    }
  };
  p_MPs->parallel_for(setMPIceStrength, "setMPIceStrength");
  Kokkos::fence();
  pumipic::RecordTime("Ice_Strength" + std::to_string(self), timer.seconds());
}

void MPMesh::calculateFinalDivergenceShear(const int useColumnPhysics, const int zeroRidgeShear){
  Kokkos::Timer timer;
  int self;
  MPI_Comm comm = p_MPs->getMPIComm();
  MPI_Comm_rank(comm, &self);

  const int  nElms     = p_mesh->getNumElements();
  const bool doRidging = (useColumnPhysics != 0);
  const bool zeroShear = (zeroRidgeShear != 0);
  //MeshFields
  auto divShear = p_mesh->getMeshField<polyMPO::MeshF_DivShear>();
  Kokkos::deep_copy(divShear, 0.0);
  if(fdsNMPsPerCell.extent(0) != (size_t)nElms)
    fdsNMPsPerCell = Kokkos::View<int*>("fdsNMPsPerCell", nElms);
  auto nMPsPerCell = fdsNMPsPerCell;
  Kokkos::deep_copy(nMPsPerCell, 0);
  //MPFields
  auto MPsStrainRate = p_MPs->getData<polyMPO::MPF_Strain_Rate>();
  auto MPsRidge      = p_MPs->getData<polyMPO::MPF_Ridge>();

  auto setMPDivShear = PS_LAMBDA(const int& elm, const int& mp, const int& mask){
    if(mask){
      double div, shr, rConv, rShear;
      finalDivergenceShearMP(MPsStrainRate(mp,0), MPsStrainRate(mp,1), MPsStrainRate(mp,2),
                             zeroShear, div, shr, rConv, rShear);
      Kokkos::atomic_add(&divShear(elm,0), div);
      Kokkos::atomic_add(&divShear(elm,1), shr);
      Kokkos::atomic_increment(&nMPsPerCell(elm));
      if(doRidging){
        MPsRidge(mp,0) = rConv;
        MPsRidge(mp,1) = rShear;
      }
    }
  };
  p_MPs->parallel_for(setMPDivShear, "setMPDivShear");

  // cell average, then units for comparison to CICE
  Kokkos::parallel_for("finalDivShearCell", nElms, KOKKOS_LAMBDA(const int elm){
    if(nMPsPerCell(elm) > 0){
      divShear(elm,0) = divShear(elm,0) / (double)nMPsPerCell(elm);
      divShear(elm,1) = divShear(elm,1) / (double)nMPsPerCell(elm);
    }
    divShear(elm,0) = divShear(elm,0) * 100.0 * 86400.0;
    divShear(elm,1) = divShear(elm,1) * 100.0 * 86400.0;
  });

  // particle -> cell mapping of ridging fields
  if(doRidging) mapMPsToCells<MPF_Ridge>();

  Kokkos::fence();
  pumipic::RecordTime("Final_Div_Shear" + std::to_string(self), timer.seconds());
}

void MPMesh::calculateStressDivergence(){

  Kokkos::Timer timer;
  int self, numProcsTot;
  MPI_Comm comm = p_MPs->getMPIComm();
  MPI_Comm_rank(comm, &self);
  MPI_Comm_size(comm, &numProcsTot);

  //Mesh Information
  auto elm2VtxConn = p_mesh->getElm2VtxConn();
  int numVtxOwned = p_mesh->getNumVerticesOwned();
  auto vtxCoords = p_mesh->getMeshField<polyMPO::MeshF_VtxCoords>();
  int numVertices = p_mesh->getNumVertices();
  auto tanLatVertexRotatedOverRadius = p_mesh->getMeshField<MeshF_TanLatVertexRotatedOverRadius>();
  auto interiorVertex = p_mesh->getMeshField<MeshF_InteriorVertex>();

  //Material Points
  auto MPsAppID  = p_MPs->getData<MPF_MP_APP_ID>();
  auto weight = p_MPs->getData<MPF_Basis_Vals>();
  auto weight_grads = p_MPs->getData<MPF_Basis_Grad_Vals>(); 
  auto mpPos = p_MPs->getData<MPF_Cur_Pos_XYZ>();
  auto MPsStress = p_MPs->getData<MPF_Stress>();
  auto mpPositions = p_MPs->getData<MPF_Cur_Pos_XYZ>(); 

  auto VtxCoeffs_new   = this->precomputedVtxCoeffs_new;
  auto vtxMatrixMass_l = this->vtxMatrixMass;
  auto nearAnEdge_l    = this->nearAnEdge;

  //Earth Radius
  double radius = 1.0;
  if(p_mesh->getGeomType() == geom_spherical_surf)
    radius=p_mesh->getSphereRadius();

  auto stress_divUV = p_mesh->getMeshField<MeshF_StressDivergence>();
  Kokkos::deep_copy(stress_divUV, 0.0);

  //Assemble fields for Stress Divergence
  auto stress_div = PS_LAMBDA(const int& elm, const int& mp, const int& mask) {
    if(mask) { //if material point is 'active'/'enabled'
      int nVtxE = elm2VtxConn(elm,0); //number of vertices bounding the element
      for(int i=0; i<nVtxE; i++){
        int vID = elm2VtxConn(elm,i+1)-1;
        
        double ramp = nearAnEdge_l(vID);
        double invM = 1.0/vtxMatrixMass_l(vID);
        invM = vtxMatrixMass_l(vID) >1e-4 ? invM : 0; 

        double w_vtx=weight(mp,i); 
        double CoordDiffs[vec4d_nEntries] = {1, (-vtxCoords(vID,0) + mpPositions(mp,0))/radius,
                                                (-vtxCoords(vID,1) + mpPositions(mp,1))/radius,
                                                (-vtxCoords(vID,2) + mpPositions(mp,2))/radius};

        auto factor = ramp * w_vtx * (VtxCoeffs_new(vID,0, 0) + VtxCoeffs_new(vID,0, 1)*CoordDiffs[1]  +
                                                                VtxCoeffs_new(vID,0, 2)*CoordDiffs[2]  +
                                                                VtxCoeffs_new(vID,0, 3)*CoordDiffs[3]) +
                                                                (1.0 - ramp) * invM * w_vtx;

        factor = factor * tanLatVertexRotatedOverRadius(vID, 0);

        auto factor1 = ramp * (w_vtx/radius) * (VtxCoeffs_new(vID, 1, 0) + VtxCoeffs_new(vID, 1, 1)*CoordDiffs[1]  +
                                                                           VtxCoeffs_new(vID, 1, 2)*CoordDiffs[2]  +
                                                                           VtxCoeffs_new(vID, 1, 3)*CoordDiffs[3]) -
                                                                           (1.0 - ramp) * invM * weight_grads(mp, i*2+0);

        auto factor2 = ramp * (w_vtx/radius) * (VtxCoeffs_new(vID, 2, 0) + VtxCoeffs_new(vID, 2, 1)*CoordDiffs[1]  +
                                                                           VtxCoeffs_new(vID, 2, 2)*CoordDiffs[2]  +
                                                                           VtxCoeffs_new(vID, 2, 3)*CoordDiffs[3]) -
                                                                           (1.0 - ramp) * invM * weight_grads(mp, i*2+1);

        Kokkos::atomic_add(&stress_divUV(vID, 0), factor1 * MPsStress(mp, 0) + factor2 * MPsStress(mp, 2) -
                                                  2 * factor * MPsStress(mp, 2));

        Kokkos::atomic_add(&stress_divUV(vID, 1), factor2 * MPsStress(mp, 1) + factor1 * MPsStress(mp, 2) +
                                                  factor * (MPsStress(mp, 0)-MPsStress(mp, 1)));
      }
    }
  };
  p_MPs->parallel_for(stress_div, " stress_div_assembly");
  Kokkos::fence();
  pumipic::RecordTime("Stress_Divergence_Reconstruction" + std::to_string(self), timer.seconds());

  timer.reset();
  if(numProcsTot>1){ 
    //Takes contribution of halo vertices and adds it in owner procs
    communicate_and_take_halo_contributions_gpu_aware(stress_divUV, numVertices, 2, 0, 0);
    //Transfer the correct values at owned vertices to halo vertices
    //communicate_and_take_halo_contributions(stress_divUV, numVertices, 2, 1, 1);
  }
  Kokkos::fence();
  pumipic::RecordTime("Stress_Divergence Communication" + std::to_string(self), timer.seconds());  
}

void MPMesh::calculateOceanStressFinal(const int useOceanStress, const int quadraticStress,
                                       const double dragCoeffRho, const double cosTurn,
                                       const double sinTurn, const int nCellsSolve){
  Kokkos::Timer timer;
  int self, numProcsTot;
  MPI_Comm comm = p_MPs->getMPIComm();
  MPI_Comm_rank(comm, &self);
  MPI_Comm_size(comm, &numProcsTot);

  const int numVtxOwned = p_mesh->getNumVerticesOwned();
  const int numVertices = p_mesh->getNumVertices();
  //MeshFields
  auto iceAreaVtx       = p_mesh->getMeshField<polyMPO::MeshF_VtxMass>();   // iceAreaVertex (same as calcOceanStressCoeff)
  auto solveVelocity    = p_mesh->getMeshField<polyMPO::MeshF_SolveVelocity>();
  auto velocity         = p_mesh->getMeshField<polyMPO::MeshF_Vel>();
  auto oceanVelocity    = p_mesh->getMeshField<polyMPO::MeshF_OceanVelocity>();
  auto totalMassFVtx    = p_mesh->getMeshField<polyMPO::MeshF_TotalMassFVtx>(); // sign(fVertex), as in gridSolveGPU
  auto oceanStressCoeff = p_mesh->getMeshField<polyMPO::MeshF_OceanStressCoeff>();
  auto oceanStress      = p_mesh->getMeshField<polyMPO::MeshF_OceanStress>();
  auto oceanStressCell  = p_mesh->getMeshField<polyMPO::MeshF_OceanStressCell>();
  auto dualArea         = p_mesh->getMeshField<polyMPO::MeshF_DualTriangleArea>();
  auto interiorVertex   = p_mesh->getMeshField<polyMPO::MeshF_InteriorVertex>();
  auto elm2VtxConn      = p_mesh->getElm2VtxConn();

  if(!useOceanStress){
    // no ocean stress: everything zero (as in ocean_stress_final)
    Kokkos::deep_copy(oceanStressCoeff, 0.0);
    Kokkos::deep_copy(oceanStress, 0.0);
    Kokkos::deep_copy(oceanStressCell, 0.0);
  }
  else{
    // 1+2. ocean stress coefficient and ocean stress on owned vertices (divided by ice area)
    Kokkos::parallel_for("oceanStressFinalVtx", numVtxOwned, KOKKOS_LAMBDA(const int vtx){
      if(solveVelocity(vtx) == 1){
        const double du = oceanVelocity(vtx,0) - velocity(vtx,0);
        const double dv = oceanVelocity(vtx,1) - velocity(vtx,1);
        double coeff = dragCoeffRho * iceAreaVtx(vtx,0);
        if(quadraticStress) coeff = coeff * Kokkos::sqrt(du*du + dv*dv);
        oceanStressCoeff(vtx,0) = coeff;
        const double s = (totalMassFVtx(vtx,0) >= 0.0) ? 1.0 : -1.0;
        oceanStress(vtx,0) = coeff * (du*cosTurn - dv*sinTurn*s) / iceAreaVtx(vtx,0);
        oceanStress(vtx,1) = coeff * (dv*cosTurn + du*sinTurn*s) / iceAreaVtx(vtx,0);
      }
      else{
        oceanStress(vtx,0) = 0.0;
        oceanStress(vtx,1) = 0.0;
      }
    });

    // 3. owner -> halo vertices
    if(numProcsTot > 1)
      communicate_and_take_halo_contributions_gpu_aware(oceanStress, numVertices, 2, 1, 1);

    // 4. vertex -> owned cells: average weighted by areaTriangle * interiorVertex
    Kokkos::parallel_for("oceanStressVtxToCell", nCellsSolve, KOKKOS_LAMBDA(const int elm){
      double sumU = 0.0, sumV = 0.0, totalArea = 0.0;
      const int nVtx = elm2VtxConn(elm,0);
      for(int i=1; i<=nVtx; i++){
        const int v = elm2VtxConn(elm,i) - 1;
        const double w = dualArea(v,0) * (double)interiorVertex(v);
        sumU      += w * oceanStress(v,0);
        sumV      += w * oceanStress(v,1);
        totalArea += w;
      }
      if(totalArea > 0.0){ sumU = sumU / totalArea; sumV = sumV / totalArea; }
      oceanStressCell(elm,0) = sumU;
      oceanStressCell(elm,1) = sumV;
    });

    // 5. multiply back by ice area (owned vertices only, as on the CPU)
    Kokkos::parallel_for("oceanStressTimesArea", numVtxOwned, KOKKOS_LAMBDA(const int vtx){
      if(solveVelocity(vtx) == 1){
        oceanStress(vtx,0) = oceanStress(vtx,0) * iceAreaVtx(vtx,0);
        oceanStress(vtx,1) = oceanStress(vtx,1) * iceAreaVtx(vtx,0);
      }
    });
  }

  // 6. cell -> particle mapping (was seaice_mpm_polympo_set_cell_to_MP)
  mapCellsToMPs<MeshF_OceanStressCell>();

  Kokkos::fence();
  pumipic::RecordTime("Ocean_Stress_Final" + std::to_string(self), timer.seconds());
}

void MPMesh::calculateITDTransport(const double dynamicsTimeStep){
  Kokkos::Timer timer;
  int self;
  MPI_Comm comm = p_MPs->getMPIComm();
  MPI_Comm_rank(comm, &self);

  //MPFields
  auto MPsStrainRate   = p_MPs->getData<polyMPO::MPF_Strain_Rate>();
  auto MPsIceAreaCat   = p_MPs->getData<polyMPO::MPF_IceAreaCategory>();
  auto MPsIceVolumeCat = p_MPs->getData<polyMPO::MPF_IceVolumeCategory>();
  auto MPsSnowVolumeCat= p_MPs->getData<polyMPO::MPF_SnowVolumeCategory>();

  auto setMPITDTransport = PS_LAMBDA(const int& elm, const int& mp, const int& mask){
    if(mask){
      const double strainDivergence = MPsStrainRate(mp,0) + MPsStrainRate(mp,1);
      const double expDelArea = Kokkos::exp(-strainDivergence * dynamicsTimeStep);
      for(int n=0; n<nIceCategories; n++){
        MPsIceAreaCat(mp,n)    = MPsIceAreaCat(mp,n)    * expDelArea;
        MPsIceVolumeCat(mp,n)  = MPsIceVolumeCat(mp,n)  * expDelArea;
        MPsSnowVolumeCat(mp,n) = MPsSnowVolumeCat(mp,n) * expDelArea;
      }
    }
  };
  p_MPs->parallel_for(setMPITDTransport, "setMPITDTransport");
  Kokkos::fence();
  pumipic::RecordTime("ITD_Transport" + std::to_string(self), timer.seconds());
}

void MPMesh::calculatePrincipalStress(const int isEVP, const double puny){
  Kokkos::Timer timer;
  int self;
  MPI_Comm comm = p_MPs->getMPIComm();
  MPI_Comm_rank(comm, &self);

  //MPFields
  auto MPsStress          = p_MPs->getData<polyMPO::MPF_Stress>();
  auto MPsReplacementPres = p_MPs->getData<polyMPO::MPF_ReplacementPressure>();
  auto MPsPrincipalStress = p_MPs->getData<polyMPO::MPF_PrincipalStress>();

  auto setMPPrincipalStress = PS_LAMBDA(const int& elm, const int& mp, const int& mask){
    if(mask){
      double sigma1, sigma2;
      principalStressMP(MPsStress(mp,0), MPsStress(mp,1), MPsStress(mp,2),
                        MPsReplacementPres(mp,0), isEVP, puny, sigma1, sigma2);
      MPsPrincipalStress(mp,0) = sigma1;
      MPsPrincipalStress(mp,1) = sigma2;
    }
  };
  p_MPs->parallel_for(setMPPrincipalStress, "setMPPrincipalStress");
  Kokkos::fence();
  pumipic::RecordTime("Principal_Stress" + std::to_string(self), timer.seconds());
}

void MPMesh::calculateOpenWater(const int nCategories){
  Kokkos::Timer timer;
  int self;
  MPI_Comm comm = p_MPs->getMPIComm();
  MPI_Comm_rank(comm, &self);

  //MeshFields
  auto iceAreaCategory = p_mesh->getMeshField<MeshF_IceAreaCategory>();
  auto openWaterArea   = p_mesh->getMeshField<MeshF_OpenWaterArea>();   // field read by polympo_getOpenWaterAreaCell_f
  const int numCells   = p_mesh->getNumElements();

  Kokkos::parallel_for("calculateOpenWater", numCells, KOKKOS_LAMBDA(const int iCell){
    double sumIceArea = 0.0;
    for(int iCategory = 0; iCategory < nCategories; iCategory++)
      sumIceArea += iceAreaCategory(iCell, iCategory);
    openWaterArea(iCell, 0) = openWaterAreaCell(sumIceArea);
  });
  Kokkos::fence();
  pumipic::RecordTime("Open_Water" + std::to_string(self), timer.seconds());
}

void MPMesh::calculateCoriolisForceCoefficient(){
  Kokkos::Timer timer;
  int self;
  MPI_Comm comm = p_MPs->getMPIComm();
  MPI_Comm_rank(comm, &self);

  //MeshFields
  auto totalMassVtx  = p_mesh->getMeshField<MeshF_TotalMassVtx>();
  auto fVertex       = p_mesh->getMeshField<MeshF_FVertex>();
  auto totalMassFVtx = p_mesh->getMeshField<MeshF_TotalMassFVtx>();
  //owned vertices only, as the CPU loop over nVerticesSolve
  const int numVtxsOwned = p_mesh->getNumVerticesOwned();

  Kokkos::parallel_for("calculateCoriolisForceCoefficient", numVtxsOwned, KOKKOS_LAMBDA(const int iVtx){
    totalMassFVtx(iVtx, 0) = coriolisForceCoefficientVtx(totalMassVtx(iVtx, 0), fVertex(iVtx, 0));
  });
  Kokkos::fence();
  pumipic::RecordTime("Coriolis_Force_Coefficient" + std::to_string(self), timer.seconds());
}

void MPMesh::calculateAirStress(){
  Kokkos::Timer timer;
  int self;
  MPI_Comm comm = p_MPs->getMPIComm();
  MPI_Comm_rank(comm, &self);

  //MeshFields
  auto airStressCell = p_mesh->getMeshField<MeshF_AirStressCell>();
  auto airStress     = p_mesh->getMeshField<MeshF_AirStress>();
  auto cellArea      = p_mesh->getMeshField<MeshF_CellArea>();
  auto cellsOnVtx    = p_mesh->getMeshField<MeshF_CellsOnVtx>();
  const int numElms  = p_mesh->getNumElements();
  //owned vertices only, as the CPU loop over nVerticesSolve
  const int numVtxsOwned = p_mesh->getNumVerticesOwned();

  //cell-area weighted average of the surrounding cells (seaice_interpolate_cell_to_vertex)
  Kokkos::parallel_for("calculateAirStress", numVtxsOwned, KOKKOS_LAMBDA(const int iVtx){
    double sumU = 0.0, sumV = 0.0, totalArea = 0.0;
    for(int i = 0; i < 3; i++){
      const int iCell = cellsOnVtx(iVtx, i);
      if(iCell < 0 || iCell >= numElms) continue;
      const double area = cellArea(iCell, 0);
      sumU      += area * airStressCell(iCell, 0);
      sumV      += area * airStressCell(iCell, 1);
      totalArea += area;
    }
    airStress(iVtx, 0) = (totalArea > 0.0) ? sumU / totalArea : 0.0;
    airStress(iVtx, 1) = (totalArea > 0.0) ? sumV / totalArea : 0.0;
  });
  Kokkos::fence();
  pumipic::RecordTime("Air_Stress" + std::to_string(self), timer.seconds());
}

void MPMesh::calculateOceanStress(const int useOceanStress, const double cosTurn, const double sinTurn){
  Kokkos::Timer timer;
  int self;
  MPI_Comm comm = p_MPs->getMPIComm();
  MPI_Comm_rank(comm, &self);

  //MeshFields
  auto oceanVelocity = p_mesh->getMeshField<MeshF_OceanVelocity>();
  auto oceanStress   = p_mesh->getMeshField<MeshF_OceanStress>();
  auto solveVelocity = p_mesh->getMeshField<MeshF_SolveVelocity>();
  auto fVertex       = p_mesh->getMeshField<MeshF_FVertex>();
  const int numVtxs      = p_mesh->getNumVertices();
  //owned vertices only, as the CPU loop over nVerticesSolve
  const int numVtxsOwned = p_mesh->getNumVerticesOwned();

  if(!useOceanStress){
    //no ocean stress: zero on all vertices, as in the CPU routine
    Kokkos::parallel_for("zeroOceanStress", numVtxs, KOKKOS_LAMBDA(const int iVtx){
      oceanStress(iVtx, 0) = 0.0;
      oceanStress(iVtx, 1) = 0.0;
    });
  }
  else{
    Kokkos::parallel_for("calculateOceanStress", numVtxsOwned, KOKKOS_LAMBDA(const int iVtx){
      if(solveVelocity(iVtx) == 1){
        double su, sv;
        oceanStressVtx(oceanVelocity(iVtx, 0), oceanVelocity(iVtx, 1), cosTurn, sinTurn,
                       fVertex(iVtx, 0), su, sv);
        oceanStress(iVtx, 0) = su;
        oceanStress(iVtx, 1) = sv;
      }
      else{
        oceanStress(iVtx, 0) = 0.0;
        oceanStress(iVtx, 1) = 0.0;
      }
    });
  }
  Kokkos::fence();
  pumipic::RecordTime("Ocean_Stress" + std::to_string(self), timer.seconds());
}

void MPMesh::calculateSurfaceTilt(const int mode, const double gravity){
  Kokkos::Timer timer;
  int self;
  MPI_Comm comm = p_MPs->getMPIComm();
  MPI_Comm_rank(comm, &self);

  //MeshFields
  auto surfaceTilt        = p_mesh->getMeshField<MeshF_SurfaceTilt>();
  auto totalMassVtx       = p_mesh->getMeshField<MeshF_TotalMassVtx>();
  auto oceanVelocity      = p_mesh->getMeshField<MeshF_OceanVelocity>();
  auto solveVelocity      = p_mesh->getMeshField<MeshF_SolveVelocity>();
  auto fVertex            = p_mesh->getMeshField<MeshF_FVertex>();
  auto seaSurfaceTiltCell = p_mesh->getMeshField<MeshF_SeaSurfaceTiltCell>();
  auto cellArea           = p_mesh->getMeshField<MeshF_CellArea>();
  auto cellsOnVtx         = p_mesh->getMeshField<MeshF_CellsOnVtx>();
  const int numElms      = p_mesh->getNumElements();
  const int numVtxs      = p_mesh->getNumVertices();
  //owned vertices only, as the CPU loop over nVerticesSolve
  const int numVtxsOwned = p_mesh->getNumVerticesOwned();

  if(mode == 0){
    //no surface tilt: zero on all vertices, as in no_surface_tilt
    Kokkos::parallel_for("zeroSurfaceTilt", numVtxs, KOKKOS_LAMBDA(const int iVtx){
      surfaceTilt(iVtx, 0) = 0.0;
      surfaceTilt(iVtx, 1) = 0.0;
    });
  }
  else{
    Kokkos::parallel_for("calculateSurfaceTilt", numVtxsOwned, KOKKOS_LAMBDA(const int iVtx){
      double su = 0.0, sv = 0.0;
      if(solveVelocity(iVtx) == 1){
        if(mode == 1){
          //geostrophic, as in surface_tilt_geostrophic
          surfaceTiltGeostrophicVtx(fVertex(iVtx, 0), totalMassVtx(iVtx, 0),
                                    oceanVelocity(iVtx, 0), oceanVelocity(iVtx, 1), su, sv);
        }
        else{
          //sea surface height gradient, as in surface_tilt_ssh_gradient:
          //cell-area weighted average of the surrounding cells (seaice_interpolate_cell_to_vertex)
          double sumU = 0.0, sumV = 0.0, totalArea = 0.0;
          for(int i = 0; i < 3; i++){
            const int iCell = cellsOnVtx(iVtx, i);
            if(iCell < 0 || iCell >= numElms) continue;
            const double area = cellArea(iCell, 0);
            sumU      += area * seaSurfaceTiltCell(iCell, 0);
            sumV      += area * seaSurfaceTiltCell(iCell, 1);
            totalArea += area;
          }
          const double tiltU = (totalArea > 0.0) ? sumU / totalArea : 0.0;
          const double tiltV = (totalArea > 0.0) ? sumV / totalArea : 0.0;
          surfaceTiltSshGradientVtx(gravity, totalMassVtx(iVtx, 0), tiltU, tiltV, su, sv);
        }
      }
      surfaceTilt(iVtx, 0) = su;
      surfaceTilt(iVtx, 1) = sv;
    });
  }
  Kokkos::fence();
  pumipic::RecordTime("Surface_Tilt" + std::to_string(self), timer.seconds());
}

void MPMesh::calculateMasks(const double areaMin, const double massMin, const int isNoSlip, const int calcMasks){
  Kokkos::Timer timer;
  int self;
  MPI_Comm comm = p_MPs->getMPIComm();
  MPI_Comm_rank(comm, &self);

  //MeshFields
  auto iceAreaCellInitial = p_mesh->getMeshField<MeshF_IceAreaCellInitial>();
  auto totalMassCell      = p_mesh->getMeshField<MeshF_TotalMassCell>();
  auto landIceMask        = p_mesh->getMeshField<MeshF_LandIceMask>();
  auto landIceMaskVertex  = p_mesh->getMeshField<MeshF_LandIceMaskVertex>();
  auto interiorVertex     = p_mesh->getMeshField<MeshF_InteriorVertex>();
  auto iceAreaVertex      = p_mesh->getMeshField<MeshF_VtxMass>();   //vertex ice area (as polympo_setIceAreaVertex_f)
  auto totalMassVtx       = p_mesh->getMeshField<MeshF_TotalMassVtx>();
  auto solveStress        = p_mesh->getMeshField<MeshF_SolveStress>();
  auto solveVelocity      = p_mesh->getMeshField<MeshF_SolveVelocity>();
  auto cellArea           = p_mesh->getMeshField<MeshF_CellArea>();
  auto cellsOnVtx         = p_mesh->getMeshField<MeshF_CellsOnVtx>();
  auto elm2ElmConn        = p_mesh->getElm2ElmConn();
  const int numElms      = p_mesh->getNumElements();
  const int numVtxs      = p_mesh->getNumVertices();
  //owned vertices only, as the CPU loop over nVerticesSolve
  const int numVtxsOwned = p_mesh->getNumVerticesOwned();

  //interpolate ice area and total mass from cells to vertices (seaice_interpolate_cell_to_vertex)
  Kokkos::parallel_for("interpolateMaskFields", numVtxsOwned, KOKKOS_LAMBDA(const int iVtx){
    double sumArea = 0.0, sumMass = 0.0, totalArea = 0.0;
    for(int i = 0; i < 3; i++){
      const int iCell = cellsOnVtx(iVtx, i);
      if(iCell < 0 || iCell >= numElms) continue;
      const double area = cellArea(iCell, 0);
      sumArea   += area * iceAreaCellInitial(iCell, 0);
      sumMass   += area * totalMassCell(iCell, 0);
      totalArea += area;
    }
    iceAreaVertex(iVtx, 0) = (totalArea > 0.0) ? sumArea / totalArea : 0.0;
    totalMassVtx(iVtx, 0)  = (totalArea > 0.0) ? sumMass / totalArea : 0.0;
  });

  if(calcMasks){
    //stress mask: cell or any neighbour has sufficient ice (stress_calculation_mask)
    Kokkos::parallel_for("stressCalculationMask", numElms, KOKKOS_LAMBDA(const int iCell){
      int mask = 0;
      if(iceAreaCellInitial(iCell, 0) > areaMin && totalMassCell(iCell, 0) > massMin && landIceMask(iCell) == 0)
        mask = 1;
      else{
        const int nNbr = elm2ElmConn(iCell, 0);
        for(int j = 1; j <= nNbr; j++){
          const int iNbr = elm2ElmConn(iCell, j) - 1;   //elm2ElmConn is 1-based
          if(iNbr < 0 || iNbr >= numElms) continue;
          if(iceAreaCellInitial(iNbr, 0) > areaMin && totalMassCell(iNbr, 0) > massMin && landIceMask(iNbr) == 0){
            mask = 1;
            break;
          }
        }
      }
      solveStress(iCell) = mask;
    });

    //velocity mask on owned vertices, 0 on halo vertices (velocity_calculation_mask)
    Kokkos::parallel_for("velocityCalculationMask", numVtxs, KOKKOS_LAMBDA(const int iVtx){
      int mask = 0;
      if(iVtx < numVtxsOwned &&
         (!isNoSlip || interiorVertex(iVtx) == 1) &&
         landIceMaskVertex(iVtx) == 0 &&
         iceAreaVertex(iVtx, 0) > areaMin && totalMassVtx(iVtx, 0) > massMin)
        mask = 1;
      solveVelocity(iVtx) = mask;
    });
  }
  Kokkos::fence();
  pumipic::RecordTime("Calculation_Masks" + std::to_string(self), timer.seconds());
}

void MPMesh::calculateOceanVelocityVertex(){
  Kokkos::Timer timer;
  int self;
  MPI_Comm comm = p_MPs->getMPIComm();
  MPI_Comm_rank(comm, &self);

  //MeshFields
  auto oceanVelocityCell = p_mesh->getMeshField<MeshF_OceanVelocityCell>();
  auto oceanVelocity     = p_mesh->getMeshField<MeshF_OceanVelocity>();
  auto cellArea          = p_mesh->getMeshField<MeshF_CellArea>();
  auto cellsOnVtx        = p_mesh->getMeshField<MeshF_CellsOnVtx>();
  const int numElms      = p_mesh->getNumElements();
  //owned vertices only, as the CPU loop over nVerticesSolve
  const int numVtxsOwned = p_mesh->getNumVerticesOwned();

  //cell-area weighted average of the surrounding cells (seaice_interpolate_cell_to_vertex)
  Kokkos::parallel_for("calculateOceanVelocityVertex", numVtxsOwned, KOKKOS_LAMBDA(const int iVtx){
    double sumU = 0.0, sumV = 0.0, totalArea = 0.0;
    for(int i = 0; i < 3; i++){
      const int iCell = cellsOnVtx(iVtx, i);
      if(iCell < 0 || iCell >= numElms) continue;
      const double area = cellArea(iCell, 0);
      sumU      += area * oceanVelocityCell(iCell, 0);
      sumV      += area * oceanVelocityCell(iCell, 1);
      totalArea += area;
    }
    oceanVelocity(iVtx, 0) = (totalArea > 0.0) ? sumU / totalArea : 0.0;
    oceanVelocity(iVtx, 1) = (totalArea > 0.0) ? sumV / totalArea : 0.0;
  });
  Kokkos::fence();
  pumipic::RecordTime("Ocean_Velocity_Vertex" + std::to_string(self), timer.seconds());
}

void MPMesh::calcBasis() {
  assert(p_mesh->getGeomType() == geom_spherical_surf);

  auto MPsPosition = p_MPs->getPositions();
  auto MPsBasis = p_MPs->getData<MPF_Basis_Vals>();
  auto MPsBasisGrads = p_MPs->getData<MPF_Basis_Grad_Vals>();
  auto MPsAppID = p_MPs->getData<MPF_MP_APP_ID>();

  auto elm2VtxConn = p_mesh->getElm2VtxConn();
  auto vtxCoords = p_mesh->getMeshField<MeshF_VtxCoords>();
  double radius = 1.0;
  if(p_mesh->getGeomType() == geom_spherical_surf)
    radius=p_mesh->getSphereRadius();

  //For Gnomonic Projection
  auto gnomProjVtx = p_mesh->getMeshField<polyMPO::MeshF_VtxGnomProj>();
  auto gnomProjElmCenter = p_mesh->getMeshField<polyMPO::MeshF_ElmCenterGnomProj>();

  bool isRotated = p_mesh->getRotatedFlag();

  auto calcbasis = PS_LAMBDA(const int& elm, const int& mp, const int& mask) {
    if(mask) { //if material point is 'active'/'enabled'
      int numVtx = elm2VtxConn(elm,0);
      Vec3d position3d(MPsPosition(mp, 0),MPsPosition(mp, 1),MPsPosition(mp, 2));
      if(isRotated){
        position3d[0] = -MPsPosition(mp, 2);
        position3d[2] = MPsPosition(mp, 0);
      }

      double mpProjX, mpProjY;
      auto gnomProjElmCenter_sub = Kokkos::subview(gnomProjElmCenter, elm, Kokkos::ALL);
      computeGnomonicProjectionAtPoint(position3d, gnomProjElmCenter_sub, mpProjX, mpProjY);
      auto gnom_vtx_subview = Kokkos::subview(gnomProjVtx, elm, Kokkos::ALL, Kokkos::ALL); 

      double basisByArea[maxVtxsPerElm] = {0.0};
      initArray(basisByArea,maxVtxsPerElm, 0.0);
      double gradBasisByArea[2*maxVtxsPerElm] = {0.0};
      initArray(gradBasisByArea,maxVtxsPerElm, 0.0);

      wachpress_weights_grads_2D(numVtx, gnom_vtx_subview, mpProjX, mpProjY, radius, basisByArea, gradBasisByArea);

      for(int i=0; i<= numVtx; i++){
        MPsBasis(mp, i) = basisByArea[i];
        MPsBasisGrads(mp, i*2+0) = gradBasisByArea[i*2 + 0];
        MPsBasisGrads(mp, i*2+1) = gradBasisByArea[i*2 + 1];
      }

      //Old method where basis functions calculated using 3D Area
      /*
      Vec3d v3d[maxVtxsPerElm+1];
      int numVtx = elm2VtxConn(elm,0);
      for(int i = 1; i<=numVtx; i++){
        v3d[i-1][0] = vtxCoords(elm2VtxConn(elm,i)-1,0);
        v3d[i-1][1] = vtxCoords(elm2VtxConn(elm,i)-1,1);
        v3d[i-1][2] = vtxCoords(elm2VtxConn(elm,i)-1,2);
      }
      v3d[numVtx][0] = vtxCoords(elm2VtxConn(elm,1)-1,0);
      v3d[numVtx][1] = vtxCoords(elm2VtxConn(elm,1)-1,1);
      v3d[numVtx][2] = vtxCoords(elm2VtxConn(elm,1)-1,2); 
      getBasisByAreaGblFormSpherical(position3d, numVtx, v3d, radius, basisByArea);
      */
    }
  };
  p_MPs->parallel_for(calcbasis, "calcbasis");
}

void MPMesh::CVTTrackingElmCenterBased(const int printVTPIndex){
  Kokkos::Timer timer;
  int numVtxs = p_mesh->getNumVertices();
  int numElms = p_mesh->getNumElements();
  auto numMPs = p_MPs->getCount();

  const auto elmCenter = p_mesh->getMeshField<polyMPO::MeshF_ElmCenterXYZ>();

  auto elm2VtxConn = p_mesh->getElm2VtxConn();
  auto elm2ElmConn = p_mesh->getElm2ElmConn();

  auto mpPositions = p_MPs->getData<MPF_Cur_Pos_XYZ>();
  auto mpTgtPos = p_MPs->getData<MPF_Tgt_Pos_XYZ>();
  auto MPs2Elm = p_MPs->getData<MPF_Tgt_Elm_ID>();
  auto MPs2Proc = p_MPs->getData<MPF_Tgt_Proc_ID>();
  auto elm2Process = p_mesh->getElm2Process();
  auto elm2global = p_mesh->getElmGlobal();

  if(printVTPIndex>=0) {
    printVTP_mesh(printVTPIndex);
  }

  Vec3dView history("positionHistory",numMPs);
  Vec3dView resultLeft("positionResult",numMPs);
  Vec3dView resultRight("positionResult",numMPs);
  Vec3dView mpTgtPosArray("positionTarget",numMPs);

  auto CVTElmCalc = PS_LAMBDA(const int& elm, const int& mp, const int&mask){
    Vec3d MP(mpPositions(mp,0),mpPositions(mp,1),mpPositions(mp,2));
    if(mask){
      int iElm = elm;
      Vec3d MPnew(mpTgtPos(mp,0),mpTgtPos(mp,1),mpTgtPos(mp,2));
      Vec3d dx = MPnew-MP;
      while(true){
        int numConnElms = elm2ElmConn(iElm,0);

        Vec3d center(elmCenter(iElm, 0), elmCenter(iElm, 1), elmCenter(iElm, 2));
        Vec3d delta = MPnew - center;

        double minDistSq = delta[0]*delta[0] + delta[1]*delta[1] + delta[2]*delta[2];
        int closestElm = -1;
        //go through all the connected elm, calc distance
        for(int i=1; i<=numConnElms; i++){
          int elmID = elm2ElmConn(iElm,i)-1;
          if (elmID >= numElms)
            continue; 
          //New delta
          Vec3d center(elmCenter(elmID, 0), elmCenter(elmID, 1), elmCenter(elmID, 2));
          delta = MPnew - center;

          double neighborDistSq = delta[0]*delta[0] + delta[1]*delta[1] + delta[2]*delta[2];
          if(neighborDistSq < minDistSq){
            closestElm = elmID;
            minDistSq = neighborDistSq;
          }
        }

        if(closestElm<0){
          MPs2Elm(mp) = iElm;
          if (elm2Process.size() > 0)
            MPs2Proc(mp) = elm2Process(iElm);
          break;
        }
        else{
          iElm = closestElm;
        }
      }
        
      if(printVTPIndex>=0 && numMPs>0){
        double d1 = dx[0];
        double d2 = dx[2];
        double d3 = dx[3];
        double m1 = MP[0];
        double m2 = MP[1];
        double m3 = MP[2];
        Vec3d MParrow = MP + dx*0.7;
        Vec3d r = MPnew * (1.0/MPnew.magnitude());
        Vec3d shift = dx.cross(r) * ((1.0-0.7)*dx.magnitude()/(dx.cross(r)).magnitude());
        Vec3d MPLeft = MParrow + shift;
        Vec3d MPRight = MParrow - shift;
        history(mp) = MP;
        resultLeft(mp) = MPLeft;
        resultRight(mp) = MPRight;
        mpTgtPosArray(mp) = MPnew;
      }
    }
  };
  p_MPs->parallel_for(CVTElmCalc,"CVTTrackingElmCenterBasedCalc");

  if(printVTPIndex>=0){
    writeMPTrackingVTP(printVTPIndex, numMPs, history, resultLeft, resultRight, mpTgtPosArray);
  }
  pumipic::RecordTime("PolyMPO_CVTTrackingElmCenterBased", timer.seconds());
}

void MPMesh::reconstructSlices() {
  if (reconstructSlice.size() == 0) return;
  Kokkos::Timer timer;
  for (auto const& [index, reconstruct] : reconstructSlice) {
    if (reconstruct) reconstruct();
  }
  reconstructSlice.clear();
  pumipic::RecordTime("PolyMPO_Reconstruct", timer.seconds());
}

bool getAnyIsMigrating(MaterialPoints* p_MPs, bool isMigrating) {
  Kokkos::Timer timer;
  MPI_Comm comm = p_MPs->getMPIComm();
  int comm_rank;
  MPI_Comm_rank(comm, &comm_rank);
  int comm_size;
  MPI_Comm_size(comm, &comm_size);

  bool anyIsMigrating = false;
  MPI_Allreduce(&isMigrating, &anyIsMigrating, 1, MPI_C_BOOL, MPI_LOR, comm);
  pumipic::RecordTime("PolyMPO_getAnyIsMigrating", timer.seconds());
  return anyIsMigrating;
}

void MPMesh::push_ahead(){
  Kokkos::Timer timer;
  //Latitude Longitude increment at mesh vertices
  p_mesh->computeRotLatLonIncr();   

  //Interpolates latitude longitude, mesh velocity increments to MPs
  //calcBasis();
  sphericalInterpolation<MeshF_RotLatLonIncr>(*this);
  sphericalInterpolation<MeshF_OnSurfVeloIncr>(*this);
  sphericalInterpolation2Fields(*this);
  //Push the MPs
  p_MPs->updateRotLatLonAndXYZ2Tgt(p_mesh->getSphereRadius(), p_mesh->getRotatedFlag());
  pumipic::RecordTime("PolyMPO_interpolateAndPush", timer.seconds());
}

bool MPMesh::push1P(){
  Kokkos::Timer timer;
  //Given target location find the new element or the last element in a partioned mesh
  //and the process it belongs to so that migration can be checked
  CVTTrackingElmCenterBased(); 
  //From the above two inputs find if any particle needs to be migrated
  bool anyIsMigrating = getAnyIsMigrating(p_MPs, p_MPs->check_migrate());
  pumipic::RecordTime("PolyMPO_trackAndCheckMigrate", timer.seconds());
  return anyIsMigrating;
}

void MPMesh::push_swap(){
  //current becomes target, target becomes -1
  p_MPs->updateMPElmID();
}

void MPMesh::push_swap_pos(){
  //current becomes target, target becomes -1
  //Making read for next push_ahead  
  p_MPs->updateMPSlice<MPF_Cur_Pos_XYZ, MPF_Tgt_Pos_XYZ>();
  p_MPs->updateMPSlice<MPF_Cur_Pos_Rot_Lat_Lon, MPF_Tgt_Pos_Rot_Lat_Lon>();
}

void MPMesh::push(){  
  Kokkos::Timer timer;

  p_mesh->computeRotLatLonIncr();

  sphericalInterpolation<MeshF_RotLatLonIncr>(*this);

  p_MPs->updateRotLatLonAndXYZ2Tgt(p_mesh->getSphereRadius(), p_mesh->getRotatedFlag());

  auto elm2Process = p_mesh->getElm2Process();

  bool anyIsMigrating = false;
  do {
    CVTTrackingElmCenterBased(); // move to Tgt_XYZ
    p_MPs->updateMPSlice<MPF_Cur_Pos_XYZ, MPF_Tgt_Pos_XYZ>(); // Tgt_XYZ becomes Cur_XYZ
    p_MPs->updateMPSlice<MPF_Cur_Pos_Rot_Lat_Lon, MPF_Tgt_Pos_Rot_Lat_Lon>(); // Tgt becomes Cur
    
    bool anyIsMigrating = getAnyIsMigrating(p_MPs, p_MPs->check_migrate());

    if(anyIsMigrating)
      p_MPs->migrate();
    else
      p_MPs->rebuild();

    p_MPs->updateMPElmID(); //update mpElm IDs slices
    reconstructSlices(); 
  }
  while (anyIsMigrating);

  pumipic::RecordTime("PolyMPO_push", timer.seconds());
}

//Start Communication routine
void MPMesh::startCommunication(){
  std::cout<<__FUNCTION__<<std::endl;
  Kokkos::Timer timer;
  int self, numProcsTot;
  MPI_Comm comm = p_MPs->getMPIComm();
  MPI_Comm_rank(comm, &self);
  MPI_Comm_size(comm, &numProcsTot); 

  //The routine should work for elements too, although currently the communication 
  //is done for vertices. For elements, the follwoing three variables should correspond 
  //to elements.
  auto entOwners = p_mesh->getVtx2Process();
  auto ent2global = p_mesh->getVtxGlobal();
  int numEntities = p_mesh->getNumVertices();

  //Loop over elements and find no of owners and halos
  Kokkos::View<int> owner_count("owner_count");
  Kokkos::View<int> halo_count("halo_count");
  Kokkos::deep_copy(owner_count, 0);
  Kokkos::deep_copy(halo_count, 0);
  Kokkos::parallel_for("countOwnerHalo", numEntities, KOKKOS_LAMBDA(const int elm){
    if (entOwners(elm)==self)
      Kokkos::atomic_add(&owner_count(), 1);
    else
      Kokkos::atomic_add(&halo_count(), 1);
  });

  Kokkos::deep_copy(numOwnersTot, owner_count);
  Kokkos::deep_copy(numHalosTot, halo_count);
  assert(numHalosTot+numOwnersTot == numEntities);
  int num_ints_per_copy = 2;

  //#Halo Cells/proc which are owners on other process
  numOwnersOnOtherProcs.resize(numProcsTot);

  //#OwnerCells/proc which are halos on other proces
  numHalosOnOtherProcs.resize(numProcsTot); 

  //For every halo cell find the owning process and the local Id in that process
  haloOwnerProcs.reserve(numHalosTot);
  haloOwnerLocalIDs.resize(numProcsTot);

  //Copy owning processes and globalIds to CPU
  auto entOwners_host = Kokkos::create_mirror_view_and_copy(Kokkos::DefaultHostExecutionSpace::memory_space(),
                        entOwners);
  auto ent2global_host = Kokkos::create_mirror_view_and_copy(Kokkos::DefaultHostExecutionSpace::memory_space(),
                         ent2global);

  //Do Map of Global To Local ID
  //Check unordered vs ordered map; which faster?
  std::map<int, int> global2local;
  //std::unordered_map<int, int> global2local;
  for (int iEnt = 0; iEnt < numEntities; iEnt++) {
    int globalID = ent2global_host(iEnt);
    global2local[globalID] = iEnt;
  }

  //Loop over all halo Entities and find the owning process
  for (auto iEnt=numOwnersTot; iEnt<numOwnersTot+numHalosTot; iEnt++){
    auto ownerProc = entOwners_host[iEnt];
    assert(entOwners_host(iEnt) != self);
    numOwnersOnOtherProcs[ownerProc] = numOwnersOnOtherProcs[ownerProc]+1;
    haloOwnerProcs.push_back(ownerProc);
  }

  MPI_Alltoall(numOwnersOnOtherProcs.data(), 1, MPI_INT, numHalosOnOtherProcs.data(), 1, MPI_INT, comm);

  // Halo Entity's Global & Local Id To Owning Process
  std::vector<std::vector<int>> sendBufs(numProcsTot);
  for (int proc = 0; proc < numProcsTot; proc++)
    sendBufs[proc].reserve(num_ints_per_copy*numOwnersOnOtherProcs[proc]);

  for (int iEnt=numOwnersTot; iEnt<numOwnersTot+numHalosTot; iEnt++) {
    auto ownerProc = entOwners_host(iEnt);
    assert(ownerProc != self);
    sendBufs[ownerProc].push_back(ent2global_host(iEnt));
    sendBufs[ownerProc].push_back(iEnt);
  }

  //Requests  
  std::vector<MPI_Request> requests;
  requests.reserve(2*numProcsTot);

  //Receive Calls
  std::vector<std::vector<int>> recvBufs(numProcsTot);
  for (int proc = 0; proc < numProcsTot; proc++) {
    if (numHalosOnOtherProcs[proc] > 0) {
      recvBufs[proc].resize(num_ints_per_copy*numHalosOnOtherProcs[proc]);
      MPI_Request req;
      MPI_Irecv(recvBufs[proc].data(), num_ints_per_copy*numHalosOnOtherProcs[proc], MPI_INT, proc, MPI_ANY_TAG, comm, &req);
      requests.push_back(req);
    }
  }
  //Send Calls
  for (int proc=0; proc<numProcsTot; proc++) {
    auto& buf=sendBufs[proc];
    if(buf.empty()) continue;
    MPI_Request req;
    MPI_Isend(buf.data(), buf.size(), MPI_INT, proc, 0, comm, &req);
    requests.push_back(req);
  }
  MPI_Waitall(requests.size(), requests.data(), MPI_STATUSES_IGNORE);
  requests.clear();

  //Now the owner process needs to look at these globalIDs convert them to localIds and send it back
  //recvBufs[p] contains global IDs of elements that halo rank p needs
  //numHalosOnOtherProcs[p] tells how many to expect from proc p
  ownerOwnerLocalIDs.resize(numProcsTot);
  ownerHaloLocalIDs.resize(numProcsTot);

  for (int proc = 0; proc < numProcsTot; proc++) {
    if (numHalosOnOtherProcs[proc] > 0) {
      ownerOwnerLocalIDs[proc].resize(numHalosOnOtherProcs[proc]);
      ownerHaloLocalIDs[proc].resize(numHalosOnOtherProcs[proc]);
      for (int i = 0; i < numHalosOnOtherProcs[proc]; i++) {
        int globalID = recvBufs[proc][i*num_ints_per_copy];
        ownerOwnerLocalIDs[proc][i] = global2local[globalID];
        ownerHaloLocalIDs[proc][i]  = recvBufs[proc][i*num_ints_per_copy+1];
      }
    }
  }

  // On the halo side, need to receive the localIds of owning Process
  for (int proc = 0; proc < numProcsTot; proc++) {
    if (numOwnersOnOtherProcs[proc] > 0) { // these are cells whose owners are in other processes
      haloOwnerLocalIDs[proc].resize(numOwnersOnOtherProcs[proc]);
      MPI_Request req;
      MPI_Irecv(haloOwnerLocalIDs[proc].data(), haloOwnerLocalIDs[proc].size(), MPI_INT, proc, MPI_ANY_TAG, comm, &req);
      requests.push_back(req);
    }
  }

  //Sends back localID of the owned cells so that HaloToOwner can be done for halo processes
  for (int proc = 0; proc < numProcsTot; proc++) {
    if (numHalosOnOtherProcs[proc]>0) {
      MPI_Request req;
      MPI_Isend(ownerOwnerLocalIDs[proc].data(), ownerOwnerLocalIDs[proc].size(), MPI_INT, proc, 1, comm, &req);
      requests.push_back(req);
    }
  }

  MPI_Waitall(requests.size(), requests.data(), MPI_STATUSES_IGNORE);

  pumipic::RecordTime("Start Communication" + std::to_string(self), timer.seconds());
}



//Writing vtp Mesh and MP history
void MPMesh::printVTP_mesh(int printVTPIndex){
  auto vtxCoords = p_mesh->getMeshField<polyMPO::MeshF_VtxCoords>();
  auto elm2VtxConn = p_mesh->getElm2VtxConn();

  auto MPsPosition = p_MPs->getPositions();

  char* fileOutput = (char *)malloc(sizeof(char) * 256); 
  sprintf(fileOutput,"polyMPO_MPMesh_mesh_%d.vtp", printVTPIndex);
  FILE * pFile = fopen(fileOutput,"w");
  free(fileOutput);

  auto h_vtxCoords = Kokkos::create_mirror_view(vtxCoords);
  IntVtx2ElmView::HostMirror h_elm2VtxConn = Kokkos::create_mirror_view(elm2VtxConn);
  const int nCells = p_mesh->getNumElements();
  const int nVertices = p_mesh->getNumVertices();
  Kokkos::deep_copy(h_vtxCoords,vtxCoords);
  Kokkos::deep_copy(h_elm2VtxConn,elm2VtxConn);
  fprintf(pFile, "<VTKFile type=\"PolyData\" version=\"1.0\" byte_order=\"LittleEndian\" header_type=\"UInt64\">\n  <PolyData>\n    <Piece NumberOfPoints=\"%d\" NumberOfVerts=\"0\" NumberOfLines=\"0\" NumberOfStrips=\"0\" NumberOfPolys=\"%d\">\n      <Points>\n        <DataArray type=\"Float32\" Name=\"Points\" NumberOfComponents=\"3\" format=\"ascii\">\n",nVertices,nCells);
  for(int i=0; i<nVertices; i++){
    fprintf(pFile, "          %f %f %f\n",h_vtxCoords(i,0),h_vtxCoords(i,1),h_vtxCoords(i,2));
  }
  fprintf(pFile, "        </DataArray>\n      </Points>\n      <Polys>\n        <DataArray type=\"Int64\" Name=\"connectivity\" format=\"ascii\">\n");
  for(int i=0; i<nCells; i++){
    fprintf(pFile, "          ");
    for(int j=0; j< h_elm2VtxConn(i,0); j++){
      fprintf(pFile, "%d ", h_elm2VtxConn(i,j+1)-1);
    } 
    fprintf(pFile, "\n");
  }
  fprintf(pFile, "        </DataArray>\n        <DataArray type=\"Int64\" Name=\"offsets\" format=\"ascii\">\n");
    
  int count = 0;
  for(int i=0;i<nCells; i++){
    count += h_elm2VtxConn(i,0);
    fprintf(pFile, "          %d\n",count);
  }
  fprintf(pFile, "        </DataArray>\n      </Polys>\n    </Piece>\n  </PolyData>\n</VTKFile>\n");
  fclose(pFile);
}

void MPMesh::writeMPTrackingVTP(int printVTPIndex, int numMPs, const Vec3dView& history, const Vec3dView& resultLeft,
                                const Vec3dView& resultRight, const Vec3dView& mpTgtPosArray){

  Vec3dView::HostMirror h_history = Kokkos::create_mirror_view(history);
  Vec3dView::HostMirror h_resultLeft = Kokkos::create_mirror_view(resultLeft);
  Vec3dView::HostMirror h_resultRight = Kokkos::create_mirror_view(resultRight);
  Vec3dView::HostMirror h_mpTgtPos = Kokkos::create_mirror_view(mpTgtPosArray);

  Kokkos::deep_copy(h_history, history);
  Kokkos::deep_copy(h_resultLeft, resultLeft);
  Kokkos::deep_copy(h_resultRight, resultRight);
  Kokkos::deep_copy(h_mpTgtPos, mpTgtPosArray);

  char* fileOutput = (char *)malloc(sizeof(char) * 256); 
  sprintf(fileOutput, "polyMPOCVTTrackingElmCenter_MPtracks_%d.vtp", printVTPIndex);
  FILE * pFile = fopen(fileOutput,"w");
  free(fileOutput);   

  fprintf(pFile, "<VTKFile type=\"PolyData\" version=\"1.0\" byte_order=\"LittleEndian\" header_type=\"UInt64\">\n  <PolyData>\n    <Piece NumberOfPoints=\"%d\" NumberOfVerts=\"0\" NumberOfLines=\"%d\" NumberOfStrips=\"0\" NumberOfPolys=\"0\">\n      <Points>\n        <DataArray type=\"Float32\" Name=\"Points\" NumberOfComponents=\"3\" format=\"ascii\">\n",numMPs*4,numMPs*2); 
  for(int i=0; i<numMPs; i++){
    fprintf(pFile,"          %f %f %f\n          %f %f %f\n          %f %f %f\n          %f %f %f\n",
      h_history(i)[0],h_history(i)[1],h_history(i)[2],
      h_mpTgtPos(i)[0],h_mpTgtPos(i)[1],h_mpTgtPos(i)[2],
      h_resultLeft(i)[0],h_resultLeft(i)[1],h_resultLeft(i)[2],
      h_resultRight(i)[0],h_resultRight(i)[1],h_resultRight(i)[2]);
  }
  fprintf(pFile,"        </DataArray>\n      </Points>\n      <Lines>\n        <DataArray type=\"Int64\" Name=\"connectivity\" format=\"ascii\">\n"); 
  for(int i=0; i<numMPs*4; i+=4){
    fprintf(pFile,"          %d %d\n          %d %d %d\n",i,i+1,i+2,i+1,i+3);
  }
  fprintf(pFile,"        </DataArray>\n        <DataArray type=\"Int64\" Name=\"offsets\" format=\"ascii\">\n");
  for(int i=0; i<numMPs*5; i+=5){
    fprintf(pFile,"          %d\n          %d\n",i+2,i+5);
  }
  fprintf(pFile,"        </DataArray>\n      </Lines>\n    </Piece>\n  </PolyData>\n</VTKFile>\n");
  fclose(pFile);

}

//These are not used currently
void MPMesh::CVTTrackingEdgeCenterBased(Vec2dView dx){
    int numElms = p_mesh->getNumElements();

    auto elm2VtxConn = p_mesh->getElm2VtxConn();
    auto elm2ElmConn = p_mesh->getElm2ElmConn();
    auto MPs2Elm = p_MPs->getData<MPF_Tgt_Elm_ID>();
    const auto vtxCoords = p_mesh->getMeshField<polyMPO::MeshF_VtxCoords>();
    auto mpPositions = p_MPs->getData<MPF_Cur_Pos_XYZ>();
    Kokkos::View<Vec2d*[maxVtxsPerElm]> edgeCenters("EdgeCenters",numElms);

    Kokkos::parallel_for("calcEdgeCenter", numElms, KOKKOS_LAMBDA(const int elm){  
        int numVtx = elm2VtxConn(elm,0);
        int v[maxVtxsPerElm];
        for(int i=0; i< numVtx; i++)
            v[i] = elm2VtxConn(elm,i+1)-1;
        for(int i=0; i< numVtx; i++){
            int idx_ip1 = (i+1)%numVtx;
            Vec2d v_i(vtxCoords(v[i],0),vtxCoords(v[i],1));
            Vec2d v_ip1(vtxCoords(v[idx_ip1],0),vtxCoords(v[idx_ip1],1));
            edgeCenters(elm,i) = (v_ip1 + v_i)*0.5;
        }
    });

    auto CVTEdgeTracking = PS_LAMBDA(const int& elm, const int& mp, const int& mask){
        Vec2d MP(mpPositions(mp,0),mpPositions(mp,1));//XXX:the input is XYZ, but we only support 2d vector
        if(mask){
            Vec2d MPnew = MP + dx(mp);
            int iElm = elm;
            while(true){
                int numVtx = elm2VtxConn(iElm,0);
                //calc dist square from each edge center to MPnew
                //calc dot products to check inside or not
                int edgeIndex = -1;
                double minDistSq = DBL_MAX;
                for(int i=0; i< numVtx; i++){
                    Vec2d edgeCenter = edgeCenters(iElm,i);
                    Vec2d delta = MPnew - edgeCenter;
                    double currentDistSq = delta[0]*delta[0] + delta[1]*delta[1];
                    double dotProduct = dx(mp).dot(delta);
                    if(dotProduct <=0){
                        edgeIndex = -1;
                        break;
                    }
                    if(currentDistSq < minDistSq){
                        edgeIndex = i+1;
                        minDistSq = currentDistSq;
                    }
                }
                if(edgeIndex <0){
                    //we get to the final elm
                    MPs2Elm(mp) = iElm; 
                    mpPositions(mp,0) = MPnew[0];
                    mpPositions(mp,1) = MPnew[1];
                    mpPositions(mp,2) = 0.0; //XXX:we only have 2d vector
                    break;
                }else{
                    //update the iELm and do the loop again
                    iElm = elm2ElmConn(iElm,edgeIndex);
                }
            } 
        }
    };
    p_MPs->parallel_for(CVTEdgeTracking,"CVTTrackingEdgeCenterBasedCalc");
}

void MPMesh::T2LTracking(Vec2dView dx){
    const auto vtxCoords = p_mesh->getMeshField<polyMPO::MeshF_VtxCoords>(); 
    auto elm2VtxConn = p_mesh->getElm2VtxConn();
    auto elm2ElmConn = p_mesh->getElm2ElmConn();

    auto mpPositions = p_MPs->getData<MPF_Cur_Pos_XYZ>();
    auto MPs2Elm = p_MPs->getData<MPF_Tgt_Elm_ID>();
    auto mpStatus = p_MPs->getData<MPF_Status>();

    auto T2LCalc = PS_LAMBDA(const int& elm, const int& mp, const int&mask){
        Vec2d MP(mpPositions(mp,0),mpPositions(mp,1));//XXX:the input is XYZ, but we only support 2d vector
        if(mask){
            int iElm = elm;
            Vec2d MPnew = MP + dx(mp);

            while(true){
                int numVtx = elm2VtxConn(iElm,0);
                bool goToNeighbour = false;
                //seperate the elm2Vtx
                int v[maxVtxsPerElm];
                for(int i=0; i< numVtx; i++)
                    v[i] = elm2VtxConn(iElm,i+1)-1;
                //get edges and perpendiculardx
                Vec2d e[maxVtxsPerElm];
                double pdx[maxVtxsPerElm];
                for(int i=0; i< numVtx; i++){
                    int idx_ip1 = (i+1)%numVtx;
                    Vec2d v_i(vtxCoords(v[i],0),vtxCoords(v[i],1));
                    Vec2d v_ip1(vtxCoords(v[idx_ip1],0),vtxCoords(v[idx_ip1],1));
                    e[i] = v_ip1 - v_i;
                    pdx[i] = (v_i - MP).cross(dx(mp));
                }

                for(int i=0; i<numVtx; i++){
                    int ip1 = (i+1)%numVtx;
                    //pdx*pdx<0 and edge is acrossed
                    if(pdx[i]*pdx[ip1] <0 && e[i].cross(Vec2d(MPnew[0]-vtxCoords(v[i],0),
                                                              MPnew[1]-vtxCoords(v[i],1)))<0){
                        //go to the next elm
                        iElm = elm2ElmConn(iElm,i+1);
                        goToNeighbour = true;
                        if(iElm <0){
                            mpStatus(mp) = 0;
                            MPs2Elm(mp) = -1;
                            goToNeighbour = false;
                        }
                    }
                }
                //if goes to the other 
                if(goToNeighbour)
                    continue; 
                //otherwise we do the update and end the loop
                MPs2Elm(mp) = iElm;
                mpPositions(mp,0) = MPnew[0];
                mpPositions(mp,1) = MPnew[1];
                mpPositions(mp,2) = 0.0; //XXX:we only have 2d vector
                break;
            }
        }
    }; 
    p_MPs->parallel_for(T2LCalc,"T2lTrackingCalc");
}

}
