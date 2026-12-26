// @HEADER
// *****************************************************************************
//        Phalanx: A Partial Differential Equation Field Evaluation
//       Kernel for Flexible Management of Complex Dependency Chains
//
// Copyright 2008 NTESS and the Phalanx contributors.
// SPDX-License-Identifier: BSD-3-Clause
// *****************************************************************************
// @HEADER

#ifndef PHALANX_PRINT_VALUES_HPP
#define PHALANX_PRINT_VALUES_HPP

#include <array>
#include <cstddef>
#include <ostream>
#include <string>
#include <tuple>
#include <type_traits>
#include <Kokkos_Core.hpp>
#include <Phalanx_MDField.hpp>
#include <Phalanx_Field.hpp>
#include <Phalanx_TypeList.hpp>

namespace PHX {

  // Specializations to check for type of array (Kokkos already supports is_view for View)
  template<typename View> struct is_dyn_rank_view : std::false_type {};
  template<typename T, typename ...Props> struct is_dyn_rank_view<Kokkos::DynRankView<T,Props...>> : std::true_type {};
  template<typename T, typename ...Props> struct is_dyn_rank_view<const Kokkos::DynRankView<T,Props...>> : std::true_type {};

  template<typename View> struct is_mdfield : std::false_type {};
  template<typename T, typename ...Props> struct is_mdfield<PHX::MDField<T,Props...>> : std::true_type {};
  template<typename T, typename ...Props> struct is_mdfield<const PHX::MDField<T,Props...>> : std::true_type {};

  template<typename View> struct is_field : std::false_type {};
  template<typename T, int Rank, typename Layout> struct is_field<PHX::Field<T,Rank,Layout>> : std::true_type {};
  template<typename T, int Rank, typename Layout> struct is_field<const PHX::Field<T,Rank,Layout>> : std::true_type {};

  namespace print_values_detail {

    /** \brief Loops over dimension D and recurses into the next one. Once all
        R indices are set, prints one "prefix(i,j,...) = value" line. A rank 0
        view holds a single value and prints as "prefix() = value". */
    template<std::size_t D, std::size_t R, typename HostView>
    void printLoop(const HostView& v, std::ostream& os, const std::string& prefix,
                   std::array<std::size_t,R>& idx)
    {
      if constexpr (D == R) {
        os << prefix << "(";
        for (std::size_t d=0; d < R; ++d)
          os << (d == 0 ? "" : ",") << idx[d];
        os << ") = " << std::apply([&](auto... i) -> decltype(auto) { return v(i...); }, idx) << std::endl;
      }
      else {
        for (idx[D]=0; idx[D] < v.extent(D); ++idx[D])
          printLoop<D+1>(v,os,prefix,idx);
      }
    }

    //! Prints every entry of a host view, treating it as rank R.
    template<std::size_t R, typename HostView>
    void printRank(const HostView& v, std::ostream& os, const std::string& prefix)
    {
      std::array<std::size_t,R> idx{};
      printLoop<0>(v,os,prefix,idx);
    }

  }

  /** \brief Prints every value of a Kokkos::View, Kokkos::DynRankView, PHX::MDField or PHX::Field.

      Values are copied to the host and printed one per line as
      "prefix(i,j,...) = value". A rank 0 view prints as "prefix() = value".

      \param view_device The view or field to print.
      \param os The stream to print to.
      \param prefix Text written at the start of each line.
      \param print_view_label If true, the view's label is written directly
             after the prefix on each line: "prefixlabel(i,j,...) = value".
             No separator is added; include one at the end of prefix if
             wanted. For a PHX::MDField or PHX::Field this is the label of its
             Kokkos view.
  */
  template<typename ViewType>
  void printValues(const ViewType& view_device, std::ostream& os, std::string prefix = "",
                   bool print_view_label = false)
  {
    static_assert(!std::is_pointer<ViewType>::value);
    
    if constexpr (is_dyn_rank_view<ViewType>::value) {
      typename ViewType::host_mirror_type v = Kokkos::create_mirror(view_device);
      Kokkos::deep_copy(v,view_device);
      // Use the device view's label: a mirror's label can differ.
      const std::string lead = print_view_label ? prefix + view_device.label() : prefix;
      // Turn the runtime rank (0 to 7) into a compile time rank.
      const auto rank = v.rank();
      PHX::mpl::for_each_index<8>([&]<std::size_t R>() {
        if (rank == R)
          print_values_detail::printRank<R>(v,os,lead);
      });
    }
    else if constexpr (Kokkos::is_view<ViewType>::value){ // Static rank View
      typename ViewType::host_mirror_type v = Kokkos::create_mirror(view_device);
      Kokkos::deep_copy(v,view_device);
      // Use the device view's label: a mirror's label can differ.
      const std::string lead = print_view_label ? prefix + view_device.label() : prefix;
      print_values_detail::printRank<ViewType::rank()>(v,os,lead);
    }
    else if constexpr (is_mdfield<ViewType>::value) {
      if constexpr (ViewType::traits::rank == 0) {
        PHX::printValues(view_device.get_view(),os,prefix,print_view_label);
      }
      else {
        PHX::printValues(view_device.get_static_view(),os,prefix,print_view_label);
      }
    }
    else if constexpr (is_field<ViewType>::value) {
      PHX::printValues(view_device.get_static_view(),os,prefix,print_view_label);
    }
    else {
      static_assert(!Kokkos::is_view<ViewType>::value &&
                    !is_dyn_rank_view<ViewType>::value &&
                    !is_mdfield<ViewType>::value &&
                    !is_field<ViewType>::value,
                    "Error: PHX::printValues() only supports Kokkos::View, Kokkos::DynRankView, PHX::MDField and PHX::Field!");
    }
  }
}

#endif
